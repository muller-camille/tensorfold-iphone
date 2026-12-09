import Foundation
import XCTest
@testable import ServerCore

/// Behaves like the phone engine where the server can tell: one conversation, a turn reads only what is new, a reply
/// cut short stays in the conversation, `ContextFull` changes nothing. A token here is a word.
final class FakeEngine: ChatEngineRunner {
    var contextTokens = 4096
    /// Tokens in the stream after the last turn, counted the way the engine counts them.
    var context = 0
    var history: [(user: String, reply: String)] = []
    var turns: [String] = []
    var resets = 0
    var primes = 0
    var reply: (String) -> [String] = { _ in ["Hello", " there", "."] }

    func reset() -> String? {
        resets += 1
        history = []
        context = 0
        return nil
    }

    func turn(text: String, maxTokens: Int, temperature: Float, onPiece: @escaping (String) -> Bool) -> EngineTurnResult {
        let read = words(text)
        if context + read + maxTokens + 1 > contextTokens { return EngineTurnResult(rc: 1, errorName: "ContextFull") }
        turns.append(text)
        let prompt = context + read
        var sent = ""
        var generated = 0
        var stopped = false
        for piece in reply(text) {
            generated += 1
            sent += piece
            if onPiece(piece) { stopped = true; break }
            if generated >= maxTokens { break }
        }
        // A reply that ends on its own samples a stop token (counted, never fed); one cut short keeps its last
        // token and <|im_end|> waiting for the next turn.
        let endedOnStopToken = !stopped && generated < maxTokens
        if endedOnStopToken { generated += 1 }
        context = prompt + generated + (endedOnStopToken ? 0 : 1)
        history.append((text, sent))
        return EngineTurnResult(promptTokensRead: read, contextTokens: context, generatedTokens: generated,
                                prefillSeconds: 0.5, decodeSeconds: 1, prefillTokensPerSecond: 10, decodeTokensPerSecond: 6)
    }

    func prime() { primes += 1 }

    private func words(_ s: String) -> Int { s.split(whereSeparator: { $0.isWhitespace }).count }
}

final class FakeSink: ResponseSink {
    var bytes = Data()
    var finished = false
    var closeAfterWrites: Int?
    private var writes = 0
    var isClosed: Bool { closeAfterWrites.map { writes >= $0 } ?? false }

    @discardableResult func write(_ data: Data) -> Bool {
        if isClosed { return false }
        writes += 1
        bytes.append(data)
        return true
    }

    func finish() { finished = true }

    var text: String { String(decoding: bytes, as: UTF8.self) }
    var status: Int { Int(text.split(separator: " ")[1]) ?? 0 }
    var body: String { text.components(separatedBy: "\r\n\r\n").dropFirst().joined(separator: "\r\n\r\n") }
    var json: [String: Any] { (try? JSONSerialization.jsonObject(with: Data(body.utf8))) as? [String: Any] ?? [:] }

    /// The body of a chunked response, its chunks joined.
    var dechunked: String {
        var out = Data()
        var rest = Data(body.utf8)
        while let lineEnd = rest.range(of: Data("\r\n".utf8)) {
            guard let size = Int(String(decoding: rest[rest.startIndex..<lineEnd.lowerBound], as: UTF8.self), radix: 16), size > 0 else { break }
            let start = lineEnd.upperBound
            out.append(rest[start..<(start + size)])
            rest = Data(rest[(start + size + 2)...])
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// The `data:` payloads of a chunked event stream, in order.
    var events: [String] {
        dechunked.components(separatedBy: "\n\n").filter { $0.hasPrefix("data: ") }.map { String($0.dropFirst(6)) }
    }

    /// The objects of a chunked newline-delimited JSON stream, in order.
    var lines: [[String: Any]] {
        dechunked.split(separator: "\n").map { (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any] ?? [:] }
    }
}

private func body(_ object: [String: Any]) -> Data { try! JSONSerialization.data(withJSONObject: object) }

private func messages(_ pairs: [(String, String)]) -> [[String: Any]] { pairs.map { ["role": $0.0, "content": $0.1] } }

final class HTTPParserTests: XCTestCase {
    func testGetWithQuery() {
        let raw = Array("GET /v1/models?x=1 HTTP/1.1\r\nHost: phone\r\nAuthorization: Bearer k\r\n\r\n".utf8)
        guard case .complete(let r, let consumed) = HTTPRequestParser.parse(raw, maxBodyBytes: 100) else { return XCTFail() }
        XCTAssertEqual(r.method, "GET")
        XCTAssertEqual(r.path, "/v1/models")
        XCTAssertEqual(r.query, "x=1")
        XCTAssertEqual(r.header("Authorization"), "Bearer k")
        XCTAssertEqual(consumed, raw.count)
    }

    func testBodyArrivesInParts() {
        let head = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 11\r\n\r\n"
        XCTAssertEqual(HTTPRequestParser.parse(Array("POST /v1/chat".utf8), maxBodyBytes: 100), .incomplete(expectsContinue: false))
        XCTAssertEqual(HTTPRequestParser.parse(Array((head + "hello").utf8), maxBodyBytes: 100), .incomplete(expectsContinue: false))
        guard case .complete(let r, _) = HTTPRequestParser.parse(Array((head + "hello world").utf8), maxBodyBytes: 100) else { return XCTFail() }
        XCTAssertEqual(String(decoding: r.body, as: UTF8.self), "hello world")
    }

    func testExpectContinue() {
        let head = "POST /x HTTP/1.1\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n"
        XCTAssertEqual(HTTPRequestParser.parse(Array(head.utf8), maxBodyBytes: 100), .incomplete(expectsContinue: true))
    }

    func testChunkedBody() {
        let raw = "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n"
        guard case .complete(let r, let consumed) = HTTPRequestParser.parse(Array(raw.utf8), maxBodyBytes: 100) else { return XCTFail() }
        XCTAssertEqual(String(decoding: r.body, as: UTF8.self), "hello world")
        XCTAssertEqual(consumed, raw.utf8.count)
        let partial = "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel"
        XCTAssertEqual(HTTPRequestParser.parse(Array(partial.utf8), maxBodyBytes: 100), .incomplete(expectsContinue: false))
    }

    func testLimits() {
        XCTAssertEqual(HTTPRequestParser.parse(Array("POST /x HTTP/1.1\r\nContent-Length: 101\r\n\r\n".utf8), maxBodyBytes: 100),
                       .invalid(status: 413, reason: "request body too large"))
        XCTAssertEqual(HTTPRequestParser.parse(Array("NONSENSE\r\n\r\n".utf8), maxBodyBytes: 100),
                       .invalid(status: 400, reason: "malformed request line"))
        XCTAssertEqual(HTTPRequestParser.parse(Array(repeating: 65, count: HTTPRequestParser.maxHeadBytes + 1), maxBodyBytes: 100),
                       .invalid(status: 431, reason: "request head too large"))
    }

    func testResponseBytes() {
        let text = String(decoding: HTTPResponse.json(["status": "ok"]).serialized(), as: UTF8.self)
        XCTAssertTrue(text.hasPrefix("HTTP/1.1 200 OK\r\n"))
        XCTAssertTrue(text.contains("Content-Length: 15\r\n"))
        XCTAssertTrue(text.contains("Connection: close\r\n"))
        XCTAssertTrue(text.hasSuffix("\r\n\r\n{\"status\":\"ok\"}"))
        XCTAssertEqual(String(decoding: HTTPWire.chunk(Data("hello".utf8)), as: UTF8.self), "5\r\nhello\r\n")
    }
}

final class ChatRequestTests: XCTestCase {
    func testDecodesOpenAIAndLlamaFields() throws {
        let r = try ChatRequest.decode(body([
            "model": "anything",
            "messages": [
                ["role": "developer", "content": "Be brief."],
                ["role": "user", "content": [["type": "text", "text": "Hi"], ["type": "text", "text": "there"]]],
            ],
            "stream": true, "stream_options": ["include_usage": true],
            "n_predict": 64, "temperature": 0, "stop": "END", "cache_prompt": false, "top_p": 0.9, "tools": [],
        ]))
        XCTAssertEqual(r.messages, [APIMessage(.system, "Be brief."), APIMessage(.user, "Hi\nthere")])
        XCTAssertTrue(r.stream)
        XCTAssertTrue(r.includeUsage)
        XCTAssertEqual(r.maxTokens, 64)
        XCTAssertEqual(r.temperature, 0)
        XCTAssertEqual(r.stop, ["END"])
        XCTAssertFalse(r.cachePrompt)
        XCTAssertEqual(try ChatRequest.decode(body(["messages": messages([("user", "x")]), "max_tokens": 5, "max_completion_tokens": 7])).maxTokens, 7)
    }

    func testRefusals() {
        func status(_ object: [String: Any]) -> String? {
            do { _ = try ChatRequest.decode(body(object)); return nil } catch let e as APIError { return e.message } catch { return "other" }
        }
        XCTAssertNotNil(status(["messages": []]))
        XCTAssertNotNil(status(["model": "x"]))
        XCTAssertNotNil(status(["messages": messages([("tool", "x")])]))
        XCTAssertNotNil(status(["messages": [["role": "user", "content": [["type": "image_url", "image_url": ["url": "x"]]]]]]))
        XCTAssertNotNil(status(["messages": messages([("user", "x")]), "n": 2]))
        XCTAssertNotNil(status(["messages": messages([("user", "x")]), "max_tokens": 0]))
        XCTAssertNotNil(try? ChatRequest.decode(Data("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":0.7}".utf8)))
        XCTAssertThrowsError(try ChatRequest.decode(Data("not json".utf8)))
    }
}

final class ConversationTests: XCTestCase {
    func testFirstTurnFoldsTheSystemMessage() throws {
        let plan = try ConversationMirror().plan(for: [APIMessage(.system, "Answer in French."), APIMessage(.user, "Hello")])
        XCTAssertTrue(plan.restart)
        XCTAssertEqual(plan.engineText, "Answer in French.\n\nHello")
    }

    func testContinuationSendsOnlyTheNewMessage() throws {
        var mirror = ConversationMirror()
        let first = try mirror.plan(for: [APIMessage(.system, "S"), APIMessage(.user, "one")])
        mirror.commit(first, reply: "  reply one\n")
        let next = try mirror.plan(for: [APIMessage(.system, "S"), APIMessage(.user, "one"), APIMessage(.assistant, "reply one"), APIMessage(.user, "two")])
        XCTAssertFalse(next.restart)
        XCTAssertEqual(next.engineText, "two")
    }

    func testEditedHistoryStartsOverWithATranscript() throws {
        var mirror = ConversationMirror()
        let first = try mirror.plan(for: [APIMessage(.user, "one")])
        mirror.commit(first, reply: "reply one")
        let edited = try mirror.plan(for: [APIMessage(.user, "one"), APIMessage(.assistant, "a different reply"), APIMessage(.user, "two")])
        XCTAssertTrue(edited.restart)
        XCTAssertEqual(edited.engineText,
                       "Earlier in this conversation:\n\nUser: one\n\nAssistant: a different reply\n\nReply to this latest message from the user:\n\ntwo")
        XCTAssertTrue(try mirror.plan(for: [APIMessage(.user, "one")]).restart, "a regenerated first turn starts over")
        XCTAssertTrue(try mirror.plan(for: [APIMessage(.user, "one"), APIMessage(.assistant, "reply one"), APIMessage(.user, "two")], reuse: false).restart)
    }

    func testNormalizing() throws {
        let plan = try ConversationMirror().plan(for: [
            APIMessage(.system, "A"), APIMessage(.system, "B"), APIMessage(.user, "u1"), APIMessage(.user, "u2"),
            APIMessage(.assistant, "a1"), APIMessage(.system, "late"), APIMessage(.user, "u3"),
        ])
        XCTAssertEqual(plan.conversation, [APIMessage(.system, "A\n\nB"), APIMessage(.user, "u1\n\nu2"),
                                           APIMessage(.assistant, "a1"), APIMessage(.user, "late\n\nu3")])
        XCTAssertThrowsError(try ConversationMirror().plan(for: [APIMessage(.user, "u"), APIMessage(.assistant, "a")]))
        XCTAssertThrowsError(try ConversationMirror().plan(for: [APIMessage(.system, "only")]))
        XCTAssertThrowsError(try ConversationMirror().plan(for: [APIMessage(.user, "  ")]))
    }

    func testStopFilterAcrossPieces() {
        var f = StopSequenceFilter(stops: ["</end>", "STOP"])
        var out = f.feed("Hello </e")
        XCTAssertEqual(out, "Hello ")
        out += f.feed("nd> more")
        XCTAssertEqual(out, "Hello ")
        XCTAssertTrue(f.hit)
        XCTAssertEqual(f.feed("ignored"), "")
        XCTAssertEqual(f.emitted, "Hello ")

        var g = StopSequenceFilter(stops: ["STOP"])
        XCTAssertEqual(g.feed("a ST"), "a ")
        XCTAssertEqual(g.feed("x"), "STx")
        XCTAssertEqual(g.feed(" S"), " ")
        XCTAssertEqual(g.finish(), "S")
        XCTAssertEqual(g.emitted, "a STx S")
        XCTAssertFalse(g.hit)

        var none = StopSequenceFilter(stops: [])
        XCTAssertEqual(none.feed("é🙂"), "é🙂")
    }
}

final class ChatServiceTests: XCTestCase {
    let service = ChatCompletionService(settings: .init(modelID: "Qwen4-35B-A3B-NVFP4"))
    let engine = FakeEngine()

    @discardableResult
    func send(_ object: [String: Any], sink: FakeSink = FakeSink()) -> (FakeSink, ServedSummary) {
        let summary = service.handle(body: body(object), runner: engine, sink: sink, id: "chatcmpl-test", created: 1)
        return (sink, summary)
    }

    func testWholeAnswer() {
        service.engineChanged(fresh: true)
        let (sink, summary) = send(["messages": messages([("system", "Be brief."), ("user", "Hi")])])
        XCTAssertEqual(sink.status, 200)
        XCTAssertTrue(sink.finished)
        let json = sink.json
        XCTAssertEqual(json["object"] as? String, "chat.completion")
        XCTAssertEqual(json["model"] as? String, "Qwen4-35B-A3B-NVFP4")
        let choice = (json["choices"] as? [[String: Any]])?.first
        XCTAssertEqual((choice?["message"] as? [String: Any])?["content"] as? String, "Hello there.")
        XCTAssertEqual(choice?["finish_reason"] as? String, "stop")
        let usage = json["usage"] as? [String: Any]
        XCTAssertEqual(usage?["completion_tokens"] as? Int, 4)
        XCTAssertEqual(usage?["prompt_tokens"] as? Int, 3)
        XCTAssertEqual(engine.resets, 0, "a fresh engine needs no reset")
        XCTAssertEqual(engine.turns, ["Be brief.\n\nHi"])
        XCTAssertEqual(engine.primes, 1)
        XCTAssertFalse(summary.reused)
    }

    func testFollowUpReusesTheEngineConversation() {
        send(["messages": messages([("user", "Hi")])])
        let (sink, summary) = send(["messages": messages([("user", "Hi"), ("assistant", "Hello there."), ("user", "How are you")])])
        XCTAssertEqual(sink.status, 200)
        XCTAssertTrue(summary.reused)
        XCTAssertEqual(engine.turns, ["Hi", "How are you"])
        XCTAssertEqual(engine.resets, 1, "only the first request, on an engine that was not known to be empty")
        let timings = sink.json["timings"] as? [String: Any]
        XCTAssertEqual(timings?["prompt_n"] as? Int, 3)
        XCTAssertEqual(timings?["cache_n"] as? Int, 5)
        XCTAssertEqual((sink.json["usage"] as? [String: Any])?["prompt_tokens"] as? Int, 8)

        send(["messages": messages([("user", "Something else")])])
        XCTAssertEqual(engine.resets, 2)
        XCTAssertEqual(engine.history.count, 1)
    }

    func testStream() {
        let (sink, summary) = send(["messages": messages([("user", "Hi")]), "stream": true, "stream_options": ["include_usage": true]])
        XCTAssertTrue(sink.text.hasPrefix("HTTP/1.1 200 OK\r\n"))
        XCTAssertTrue(sink.text.contains("Content-Type: text/event-stream\r\n"))
        XCTAssertTrue(sink.text.hasSuffix("0\r\n\r\n"))
        let events = sink.events
        XCTAssertEqual(events.last, "[DONE]")
        let chunks = events.dropLast().map { (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any] ?? [:] }
        let deltas = chunks.compactMap { (($0["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any])?["content"] as? String }
        XCTAssertEqual(deltas.joined(), "Hello there.")
        XCTAssertEqual(((chunks.first?["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any])?["role"] as? String, "assistant")
        let finish = chunks.compactMap { ($0["choices"] as? [[String: Any]])?.first?["finish_reason"] as? String }
        XCTAssertEqual(finish, ["stop"])
        XCTAssertEqual((chunks.last?["usage"] as? [String: Any])?["completion_tokens"] as? Int, 4)
        XCTAssertEqual(summary.generatedTokens, 4)
    }

    func testStopSequenceAndLength() {
        engine.reply = { _ in ["one", " two", " END", " three"] }
        let (sink, _) = send(["messages": messages([("user", "Count")]), "stop": [" END"]])
        let choice = (sink.json["choices"] as? [[String: Any]])?.first
        XCTAssertEqual((choice?["message"] as? [String: Any])?["content"] as? String, "one two")
        XCTAssertEqual(choice?["finish_reason"] as? String, "stop")
        let (followUp, summary) = send(["messages": messages([("user", "Count"), ("assistant", "one two"), ("user", "Again")]), "max_tokens": 2])
        XCTAssertTrue(summary.reused, "the client's copy of a cut reply still continues the conversation")
        XCTAssertEqual(((followUp.json["choices"] as? [[String: Any]])?.first)?["finish_reason"] as? String, "length")
    }

    func testClientLeavingStopsTheReply() {
        engine.reply = { _ in Array(repeating: " word", count: 50) }
        let sink = FakeSink()
        sink.closeAfterWrites = 4
        let (_, summary) = send(["messages": messages([("user", "Talk")]), "stream": true], sink: sink)
        XCTAssertTrue(summary.clientLeft)
        XCTAssertLessThan(engine.history[0].reply.count, 50 * 5)
        XCTAssertTrue(sink.finished)
    }

    func testContextFull() {
        engine.contextTokens = 1025
        let (sink, summary) = send(["messages": messages([("user", "Hi")])])
        XCTAssertEqual(sink.status, 200, "the default reply length gives way when it does not fit")
        XCTAssertEqual(summary.generatedTokens, 4)
        let (full, _) = send(["messages": messages([("user", "Hi"), ("assistant", "Hello there."), ("user", "More")]), "max_tokens": 1028])
        XCTAssertEqual(full.status, 400)
        XCTAssertEqual((full.json["error"] as? [String: Any])?["code"] as? String, "context_length_exceeded")
        let (after, again) = send(["messages": messages([("user", "Hi"), ("assistant", "Hello there."), ("user", "More")]), "max_tokens": 8])
        XCTAssertEqual(after.status, 200)
        XCTAssertTrue(again.reused, "a refused turn leaves the conversation as it was")
    }

    func testBadRequest() {
        let (sink, summary) = send(["messages": messages([("assistant", "Hi")])])
        XCTAssertEqual(sink.status, 400)
        XCTAssertEqual(summary.status, 400)
        XCTAssertTrue(engine.turns.isEmpty)
    }
}

final class FrontDeskTests: XCTestCase {
    let desk = APIFrontDesk(apiKey: "tf-secret", modelID: "Qwen4", contextTokens: 4096, ready: true)

    func status(_ action: APIFrontDesk.Action) -> Int {
        if case .respond(let r) = action { return r.status }
        return 0
    }

    func testKeyRules() {
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/health"))), 200)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/"))), 200)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/v1/models"))), 401)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/v1/models", headers: ["authorization": "Bearer wrong"]))), 401)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/v1/models/", headers: ["authorization": "Bearer tf-secret"]))), 200)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/models", headers: ["x-api-key": "tf-secret"]))), 200)
        let chat = desk.handle(HTTPRequest(method: "POST", path: "/v1/chat/completions", headers: ["authorization": "bearer tf-secret"], body: Data("{}".utf8)))
        guard case .chat(let b, let api) = chat else { return XCTFail() }
        XCTAssertEqual(b, Data("{}".utf8))
        XCTAssertEqual(api, .openAI)
        var open = desk
        open.apiKey = nil
        XCTAssertEqual(status(open.handle(HTTPRequest(method: "GET", path: "/v1/models"))), 200)
    }

    func testOtherRoutes() {
        let auth = ["authorization": "Bearer tf-secret"]
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "OPTIONS", path: "/v1/chat/completions"))), 204)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/nope", headers: auth))), 404)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "GET", path: "/v1/chat/completions", headers: auth))), 405)
        XCTAssertEqual(status(desk.handle(HTTPRequest(method: "POST", path: "/v1/completions", headers: auth))), 501)
        var loading = desk
        loading.ready = false
        XCTAssertEqual(status(loading.handle(HTTPRequest(method: "GET", path: "/health"))), 503)
        XCTAssertEqual(status(loading.handle(HTTPRequest(method: "POST", path: "/v1/chat/completions", headers: auth))), 503)
    }

    func testKeysAndComparison() {
        let a = APIFrontDesk.makeKey(), b = APIFrontDesk.makeKey()
        XCTAssertNotEqual(a, b)
        XCTAssertTrue(a.hasPrefix("tf-"))
        XCTAssertEqual(a.count, 35)
        XCTAssertTrue(APIFrontDesk.constantTimeEqual("abc", "abc"))
        XCTAssertFalse(APIFrontDesk.constantTimeEqual("abc", "abcd"))
        XCTAssertFalse(APIFrontDesk.constantTimeEqual("abd", "abc"))
    }
}

final class OllamaRequestTests: XCTestCase {
    func testChat() throws {
        let r = try OllamaRequest.decode(body([
            "model": "qwen4", "messages": messages([("system", "Be brief."), ("user", "Hi")]),
            "options": ["temperature": 0, "num_predict": 64, "stop": ["END"], "top_k": 5], "keep_alive": "5m", "format": "",
        ]), generate: false)
        XCTAssertEqual(r.model, "qwen4")
        XCTAssertEqual(r.turn, TurnRequest(messages: [APIMessage(.system, "Be brief."), APIMessage(.user, "Hi")], stream: true,
                                           maxTokens: 64, temperature: 0, stop: ["END"]))
        let unlimited = try OllamaRequest.decode(body(["messages": messages([("user", "Hi")]), "stream": false, "options": ["num_predict": -1]]), generate: false)
        XCTAssertEqual(unlimited.turn?.maxTokens, nil)
        XCTAssertEqual(unlimited.turn?.stream, false)
    }

    func testGenerate() throws {
        let r = try OllamaRequest.decode(body(["model": "qwen4", "prompt": "Why is the sky blue?", "system": "Answer in French."]), generate: true)
        XCTAssertEqual(r.turn?.messages, [APIMessage(.system, "Answer in French."), APIMessage(.user, "Why is the sky blue?")])
    }

    func testEmptyRequestsLoad() throws {
        XCTAssertNil(try OllamaRequest.decode(body(["model": "qwen4"]), generate: false).turn)
        XCTAssertNil(try OllamaRequest.decode(body(["model": "qwen4", "messages": []]), generate: false).turn)
        XCTAssertNil(try OllamaRequest.decode(body(["model": "qwen4", "prompt": ""]), generate: true).turn)
    }

    func testRefusals() {
        func refused(_ object: [String: Any], generate: Bool) -> Bool {
            (try? OllamaRequest.decode(body(object), generate: generate)) == nil
        }
        XCTAssertTrue(refused(["messages": [["role": "user", "content": "x", "images": ["aGk="]]]], generate: false))
        XCTAssertTrue(refused(["messages": messages([("tool", "x")])], generate: false))
        XCTAssertTrue(refused(["messages": messages([("user", "x")]), "format": "json"], generate: false))
        XCTAssertTrue(refused(["messages": messages([("user", "x")]), "format": ["type": "object"]], generate: false))
        XCTAssertTrue(refused(["prompt": "x", "raw": true], generate: true))
        XCTAssertTrue(refused(["prompt": "def f(", "suffix": "return 1"], generate: true))
        XCTAssertTrue(refused(["prompt": "x", "images": ["aGk="]], generate: true))
        XCTAssertTrue(refused(["messages": messages([("user", "x")]), "options": ["num_predict": 0]], generate: false))
        XCTAssertFalse(refused(["prompt": "x", "raw": false, "suffix": "", "context": [1, 2]], generate: true))
    }
}

final class OllamaServiceTests: XCTestCase {
    let service = ChatCompletionService(settings: .init(modelID: "Qwen4-35B-A3B-NVFP4"))
    let engine = FakeEngine()

    @discardableResult
    func send(_ object: [String: Any], _ api: ChatAPI, sink: FakeSink = FakeSink()) -> (FakeSink, ServedSummary) {
        (sink, service.handle(body: body(object), api: api, runner: engine, sink: sink))
    }

    func testChatStreamsLines() {
        let (sink, summary) = send(["model": "qwen4", "messages": messages([("user", "Hi")])], .ollamaChat)
        XCTAssertEqual(sink.status, 200)
        XCTAssertTrue(sink.text.contains("Content-Type: application/x-ndjson\r\n"))
        XCTAssertTrue(sink.text.hasSuffix("0\r\n\r\n"))
        let lines = sink.lines
        XCTAssertEqual(lines.count, 4)
        XCTAssertEqual(lines.compactMap { ($0["message"] as? [String: Any])?["content"] as? String }.joined(), "Hello there.")
        XCTAssertEqual(lines.dropLast().compactMap { $0["done"] as? Bool }, [false, false, false])
        let last = lines.last ?? [:]
        XCTAssertEqual(last["done"] as? Bool, true)
        XCTAssertEqual(last["done_reason"] as? String, "stop")
        XCTAssertEqual(last["model"] as? String, "qwen4", "the model name the client asked for is echoed")
        XCTAssertEqual(last["eval_count"] as? Int, 4)
        XCTAssertEqual(last["prompt_eval_count"] as? Int, 1)
        XCTAssertEqual(last["eval_duration"] as? Int, 1_000_000_000)
        XCTAssertNotNil(last["total_duration"] as? Int)
        XCTAssertTrue((last["created_at"] as? String)?.hasSuffix("Z") ?? false)
        XCTAssertEqual(summary.api, .ollamaChat)
    }

    func testChatWholeAndContinued() {
        send(["messages": messages([("user", "Hi")]), "stream": false], .ollamaChat)
        let (sink, summary) = send(["messages": messages([("user", "Hi"), ("assistant", "Hello there."), ("user", "More")]), "stream": false,
                                    "options": ["num_predict": 2]], .ollamaChat)
        XCTAssertTrue(summary.reused)
        XCTAssertEqual(engine.turns, ["Hi", "More"])
        XCTAssertTrue(sink.text.contains("Content-Type: application/json\r\n"))
        let json = sink.json
        XCTAssertEqual((json["message"] as? [String: Any])?["content"] as? String, "Hello there")
        XCTAssertEqual(json["done_reason"] as? String, "length")
        XCTAssertEqual(json["model"] as? String, "Qwen4-35B-A3B-NVFP4", "no model asked for: the loaded one")
    }

    func testGenerate() {
        let (sink, _) = send(["prompt": "Hi", "system": "Be brief.", "stream": false], .ollamaGenerate)
        XCTAssertEqual(sink.json["response"] as? String, "Hello there.")
        XCTAssertNil(sink.json["message"])
        XCTAssertEqual(engine.turns, ["Be brief.\n\nHi"])
        let (streamed, _) = send(["prompt": "Again"], .ollamaGenerate)
        XCTAssertEqual(streamed.lines.compactMap { $0["response"] as? String }.joined(), "Hello there.")
        XCTAssertEqual(engine.resets, 2, "every generate request stands alone")
    }

    func testLoadRequestRunsNothing() {
        let (sink, summary) = send(["model": "qwen4", "messages": []], .ollamaChat)
        XCTAssertEqual(sink.status, 200)
        XCTAssertEqual(sink.json["done"] as? Bool, true)
        XCTAssertEqual(sink.json["done_reason"] as? String, "load")
        XCTAssertTrue(engine.turns.isEmpty)
        XCTAssertEqual(summary.status, 200)
    }

    func testErrorsInOllamaShape() {
        let (sink, _) = send(["messages": messages([("user", "x")]), "format": "json"], .ollamaChat)
        XCTAssertEqual(sink.status, 400)
        XCTAssertNotNil(sink.json["error"] as? String)
        let (late, _) = send(["messages": messages([("assistant", "x")])], .ollamaChat)
        XCTAssertEqual(late.status, 400)
        XCTAssertNotNil(late.json["error"] as? String, "a conversation refused after decoding is answered in Ollama's shape too")
        engine.contextTokens = 10
        let (full, _) = send(["messages": messages([("user", "Hi")]), "options": ["num_predict": 50]], .ollamaChat)
        XCTAssertEqual(full.lines.last?["error"] as? String,
                       "the conversation plus the reply length asked for (10 tokens) does not fit in the 10-token context: start a new conversation or ask for a shorter reply")
    }
}

final class OllamaFrontDeskTests: XCTestCase {
    let desk = APIFrontDesk(apiKey: "tf-secret", modelID: "Qwen4-35B-A3B-NVFP4", contextTokens: 8192, ready: true,
                            details: ModelDetails(family: "qwen4", parameterSize: "35B-A3B", quantization: "NVFP4", sizeBytes: 46_900_000_000))
    let auth = ["authorization": "Bearer tf-secret"]

    func response(_ action: APIFrontDesk.Action) -> HTTPResponse? {
        if case .respond(let r) = action { return r }
        return nil
    }

    func json(_ r: HTTPResponse?) -> [String: Any] {
        r.flatMap { (try? JSONSerialization.jsonObject(with: $0.body)) as? [String: Any] } ?? [:]
    }

    func testModelRoutes() {
        XCTAssertEqual(json(response(desk.handle(HTTPRequest(method: "GET", path: "/api/version"))))["version"] as? String, OllamaInfo.version)
        let tags = json(response(desk.handle(HTTPRequest(method: "GET", path: "/api/tags", headers: auth))))
        let model = (tags["models"] as? [[String: Any]])?.first
        XCTAssertEqual(model?["name"] as? String, "Qwen4-35B-A3B-NVFP4")
        XCTAssertEqual((model?["details"] as? [String: Any])?["quantization_level"] as? String, "NVFP4")
        let show = json(response(desk.handle(HTTPRequest(method: "POST", path: "/api/show", headers: auth, body: body(["model": "x"])))))
        XCTAssertEqual((show["model_info"] as? [String: Any])?["qwen4.context_length"] as? Int, 8192)
        XCTAssertEqual(show["capabilities"] as? [String], ["completion"])
        let ps = json(response(desk.handle(HTTPRequest(method: "GET", path: "/api/ps", headers: auth))))
        XCTAssertEqual((ps["models"] as? [[String: Any]])?.count, 1)
        var loading = desk
        loading.ready = false
        XCTAssertEqual((json(response(loading.handle(HTTPRequest(method: "GET", path: "/api/ps", headers: auth))))["models"] as? [Any])?.count, 0)
    }

    func testChatRoutesAndRefusals() {
        guard case .chat(_, let api) = desk.handle(HTTPRequest(method: "POST", path: "/api/chat", headers: auth)) else { return XCTFail() }
        XCTAssertEqual(api, .ollamaChat)
        guard case .chat(_, let generate) = desk.handle(HTTPRequest(method: "POST", path: "/api/generate", headers: auth)) else { return XCTFail() }
        XCTAssertEqual(generate, .ollamaGenerate)

        let noKey = response(desk.handle(HTTPRequest(method: "POST", path: "/api/chat")))
        XCTAssertEqual(noKey?.status, 401)
        XCTAssertNotNil(json(noKey)["error"] as? String, "Ollama's shape under /api/")
        for (method, path) in [("POST", "/api/pull"), ("POST", "/api/embed"), ("DELETE", "/api/delete"), ("POST", "/api/blobs/sha256:abc")] {
            let r = response(desk.handle(HTTPRequest(method: method, path: path, headers: auth)))
            XCTAssertEqual(r?.status, 501, path)
            XCTAssertNotNil(json(r)["error"] as? String, path)
        }
        XCTAssertEqual(response(desk.handle(HTTPRequest(method: "GET", path: "/api/chat", headers: auth)))?.status, 405)
    }

    func testHead() {
        let head = response(desk.handle(HTTPRequest(method: "HEAD", path: "/")))
        XCTAssertEqual(head?.status, 200)
        let text = String(decoding: head?.serialized() ?? Data(), as: UTF8.self)
        XCTAssertTrue(text.hasSuffix("\r\n\r\n"), "no body")
        XCTAssertFalse(text.contains("Content-Length: 0\r\n"), "the length of the body a GET would get")
        XCTAssertEqual(response(desk.handle(HTTPRequest(method: "HEAD", path: "/api/chat", headers: auth)))?.status, 405)
    }
}
