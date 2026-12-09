import Foundation

/// What one engine turn reports back. The app fills it from the engine's own `TurnStats`.
public struct EngineTurnResult: Sendable {
    public var rc: Int32
    public var errorName: String
    /// Tokens read this turn: the part of the conversation the stream had not seen.
    public var promptTokensRead: Int
    /// Tokens the stream holds after the turn, the reply's closing ids included.
    public var contextTokens: Int
    public var generatedTokens: Int
    public var prefillSeconds: Double
    public var decodeSeconds: Double
    public var prefillTokensPerSecond: Double
    public var decodeTokensPerSecond: Double

    public init(rc: Int32 = 0, errorName: String = "", promptTokensRead: Int = 0, contextTokens: Int = 0,
                generatedTokens: Int = 0, prefillSeconds: Double = 0, decodeSeconds: Double = 0,
                prefillTokensPerSecond: Double = 0, decodeTokensPerSecond: Double = 0) {
        self.rc = rc
        self.errorName = errorName
        self.promptTokensRead = promptTokensRead
        self.contextTokens = contextTokens
        self.generatedTokens = generatedTokens
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.decodeTokensPerSecond = decodeTokensPerSecond
    }
}

/// The engine as the server drives it. Every call is made from the engine's serial queue.
public protocol ChatEngineRunner: AnyObject {
    var contextTokens: Int { get }
    /// Forgets the conversation. Returns nil on success, else what went wrong.
    func reset() -> String?
    /// One turn: `text` is the next user message; return true from `onPiece` to stop the reply.
    func turn(text: String, maxTokens: Int, temperature: Float, onPiece: @escaping (String) -> Bool) -> EngineTurnResult
    /// Reads ahead what the next turn starts with, after the answer has gone out.
    func prime()
}

/// Where a response goes. `write` queues bytes and returns false once the client has gone.
public protocol ResponseSink: AnyObject {
    var isClosed: Bool { get }
    @discardableResult func write(_ data: Data) -> Bool
    /// Closes the connection after the bytes queued so far.
    func finish()
}

/// One served request, for the app's request list and event log. It never holds the text of a chat.
public struct ServedSummary: Equatable, Sendable {
    public var api = ChatAPI.openAI
    public var status = 200
    public var streamed = false
    /// The request continued the engine's conversation, so only its new message was read.
    public var reused = false
    public var promptTokens = 0
    public var promptTokensRead = 0
    public var generatedTokens = 0
    public var prefillTokensPerSecond = 0.0
    public var decodeTokensPerSecond = 0.0
    public var finishReason: String?
    public var error: String?
    public var clientLeft = false

    public init() {}
}

/// Which API a chat request came in by. The turn is the same; the request and response formats differ.
public enum ChatAPI: String, Sendable {
    /// `POST /v1/chat/completions`
    case openAI = "openai"
    /// `POST /api/chat`
    case ollamaChat = "ollama chat"
    /// `POST /api/generate`
    case ollamaGenerate = "ollama generate"
}

/// A chat turn in the server's own terms, whichever API it came in by.
public struct TurnRequest: Equatable, Sendable {
    public var messages: [APIMessage]
    public var stream: Bool
    public var maxTokens: Int?
    public var temperature: Float?
    public var stop: [String]
    /// False asks for the conversation to be read again from the start (llama.cpp's `cache_prompt`).
    public var cachePrompt: Bool

    public init(messages: [APIMessage], stream: Bool, maxTokens: Int? = nil, temperature: Float? = nil,
                stop: [String] = [], cachePrompt: Bool = true) {
        self.messages = messages
        self.stream = stream
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.stop = stop
        self.cachePrompt = cachePrompt
    }
}

/// How a finished turn went, for the response's closing part.
public struct TurnOutcome: Sendable {
    public var text: String
    /// "stop" or "length".
    public var finishReason: String
    /// The whole prompt in the stream, cached part included.
    public var promptTokens: Int
    /// The part of it read this turn.
    public var promptTokensRead: Int
    public var generatedTokens: Int
    public var prefillSeconds: Double
    public var decodeSeconds: Double
    public var prefillTokensPerSecond: Double
    public var decodeTokensPerSecond: Double
    /// From the request's arrival at the engine to the end of the reply.
    public var totalSeconds: Double
}

/// One API's response format. Stream parts come back as whole chunks of a chunked body.
protocol TurnFormat {
    func error(_ error: APIError) -> HTTPResponse
    func streamHead() -> Data
    /// Sent before the first piece (may be empty).
    func streamOpening() -> Data
    func streamPiece(_ text: String) -> Data
    /// Everything after the last piece, short of the chunked body's end.
    func streamClosing(_ outcome: TurnOutcome) -> Data
    func streamError(_ error: APIError) -> Data
    func whole(_ outcome: TurnOutcome) -> HTTPResponse
}

/// Serves chat requests (OpenAI's `/v1/chat/completions`, Ollama's `/api/chat` and `/api/generate`) on the one
/// engine conversation. Not thread-safe: call it from the engine's serial queue only, which also makes requests wait
/// their turn. `@unchecked Sendable`: it is handed to that queue and used from there only.
public final class ChatCompletionService: @unchecked Sendable {
    public struct Settings: Sendable {
        public var modelID: String
        /// Reply length when the request names none.
        public var defaultMaxTokens = 1024
        /// When that default does not fit in what is left of the context, one more try with this.
        public var fallbackMaxTokens = 256
        /// When the request names none: Qwen's recommendation for replies without thinking.
        public var defaultTemperature: Float = 0.7

        public init(modelID: String) { self.modelID = modelID }
    }

    public var settings: Settings
    public private(set) var mirror = ConversationMirror()
    /// The engine holds no conversation (just loaded, or reset): a restart needs no reset of its own.
    public private(set) var engineFresh = false

    public init(settings: Settings) {
        self.settings = settings
    }

    /// The engine's conversation changed outside the server (a load, a reset, the app's own chat).
    public func engineChanged(fresh: Bool) {
        mirror.clear()
        engineFresh = fresh
    }

    @discardableResult
    public func handle(body: Data, api: ChatAPI = .openAI, runner: ChatEngineRunner, sink: ResponseSink,
                       id: String = "chatcmpl-" + randomHex(12),
                       created: Int = Int(Date().timeIntervalSince1970)) -> ServedSummary {
        var summary = ServedSummary()
        summary.api = api
        let format: TurnFormat
        let turn: TurnRequest
        do {
            switch api {
            case .openAI:
                let request = try ChatRequest.decode(body)
                format = OpenAIFormat(id: id, created: created, model: settings.modelID, includeUsage: request.includeUsage)
                turn = request.turn
            case .ollamaChat, .ollamaGenerate:
                let request = try OllamaRequest.decode(body, generate: api == .ollamaGenerate)
                let ollama = OllamaFormat(generate: api == .ollamaGenerate, model: request.model ?? settings.modelID)
                guard let asked = request.turn else {
                    // Ollama's way to load a model: nothing to say. The model is loaded already.
                    sink.write(ollama.loaded().serialized())
                    sink.finish()
                    return summary
                }
                format = ollama
                turn = asked
            }
        } catch let error as APIError {
            return fail(error, api.errorFormat, sink, &summary)
        } catch {
            return fail(.badRequest(String(describing: error)), api.errorFormat, sink, &summary)
        }
        return run(turn, format: format, runner: runner, sink: sink, summary: summary)
    }

    private func fail(_ error: APIError, _ format: (APIError) -> HTTPResponse, _ sink: ResponseSink,
                      _ summary: inout ServedSummary) -> ServedSummary {
        sink.write(format(error).serialized())
        sink.finish()
        summary.status = error.status
        summary.error = error.message
        return summary
    }

    private func run(_ request: TurnRequest, format: TurnFormat, runner: ChatEngineRunner, sink: ResponseSink,
                     summary initial: ServedSummary) -> ServedSummary {
        var summary = initial
        let started = Date()
        let plan: TurnPlan
        do {
            plan = try mirror.plan(for: request.messages, reuse: request.cachePrompt)
        } catch let error as APIError {
            return fail(error, format.error, sink, &summary)
        } catch {
            return fail(.badRequest(String(describing: error)), format.error, sink, &summary)
        }
        summary.streamed = request.stream
        guard !sink.isClosed else {
            summary.clientLeft = true
            summary.error = "the client left before its turn"
            return summary
        }

        let context = runner.contextTokens
        var maxTokens = min(request.maxTokens ?? settings.defaultMaxTokens, context)
        let temperature = request.temperature ?? settings.defaultTemperature

        if plan.restart {
            mirror.clear()
            if !engineFresh {
                if let why = runner.reset() {
                    return fail(APIError(status: 500, message: "engine reset failed: \(why)", type: "server_error"),
                                format.error, sink, &summary)
                }
                engineFresh = true
            }
        }
        summary.reused = !plan.restart

        var filter = StopSequenceFilter(stops: request.stop)
        var clientLeft = false
        if request.stream {
            sink.write(format.streamHead())
            let opening = format.streamOpening()
            if !opening.isEmpty { sink.write(opening) }
        }
        let onPiece: (String) -> Bool = { piece in
            if filter.hit || clientLeft { return true }
            let out = filter.feed(piece)
            if request.stream, !out.isEmpty, !sink.write(format.streamPiece(out)) { clientLeft = true }
            if sink.isClosed { clientLeft = true }
            return filter.hit || clientLeft
        }

        var result = runner.turn(text: plan.engineText, maxTokens: maxTokens, temperature: temperature, onPiece: onPiece)
        if result.rc != 0, result.errorName == "ContextFull", request.maxTokens == nil,
           maxTokens > settings.fallbackMaxTokens, filter.emitted.isEmpty {
            maxTokens = settings.fallbackMaxTokens
            result = runner.turn(text: plan.engineText, maxTokens: maxTokens, temperature: temperature, onPiece: onPiece)
        }
        let tail = filter.finish()
        if request.stream, !tail.isEmpty, !clientLeft { sink.write(format.streamPiece(tail)) }
        summary.clientLeft = clientLeft

        guard result.rc == 0 else {
            let error: APIError
            if result.errorName == "ContextFull" {
                // Nothing changed in the engine: the mirror still describes it.
                error = APIError(status: 400,
                                 message: "the conversation plus the reply length asked for (\(maxTokens) tokens) does not fit in the \(context)-token context: start a new conversation or ask for a shorter reply",
                                 code: "context_length_exceeded")
            } else {
                // The engine starts its stream over after a failed turn; so does the server.
                mirror.clear()
                engineFresh = false
                error = APIError(status: 500, message: "engine error: \(result.errorName)", type: "server_error")
            }
            summary.status = error.status
            summary.error = error.message
            if request.stream {
                sink.write(format.streamError(error))
                sink.write(HTTPWire.lastChunk)
            } else {
                sink.write(format.error(error).serialized())
            }
            sink.finish()
            return summary
        }

        // The engine keeps the reply even when it was cut short; the mirror keeps what the client was sent.
        engineFresh = false
        mirror.commit(plan, reply: filter.emitted)

        let generated = result.generatedTokens
        let endedOnStopToken = !filter.hit && !clientLeft && generated < maxTokens
        // The stream holds the prompt, the reply's tokens and the closing ids; the stop token is counted in
        // `generated` but never fed, while a reply cut short has its last token and <|im_end|> waiting.
        let promptTokens = max(result.promptTokensRead, result.contextTokens - generated - (endedOnStopToken ? 0 : 1))
        let outcome = TurnOutcome(
            text: filter.emitted,
            finishReason: filter.hit || endedOnStopToken ? "stop" : "length",
            promptTokens: promptTokens,
            promptTokensRead: result.promptTokensRead,
            generatedTokens: generated,
            prefillSeconds: result.prefillSeconds,
            decodeSeconds: result.decodeSeconds,
            prefillTokensPerSecond: result.prefillTokensPerSecond,
            decodeTokensPerSecond: result.decodeTokensPerSecond,
            totalSeconds: Date().timeIntervalSince(started)
        )
        summary.finishReason = outcome.finishReason
        summary.promptTokens = promptTokens
        summary.promptTokensRead = result.promptTokensRead
        summary.generatedTokens = generated
        summary.prefillTokensPerSecond = result.prefillTokensPerSecond
        summary.decodeTokensPerSecond = result.decodeTokensPerSecond

        if request.stream {
            if !clientLeft {
                sink.write(format.streamClosing(outcome))
                sink.write(HTTPWire.lastChunk)
            }
        } else if !clientLeft {
            sink.write(format.whole(outcome).serialized())
        }
        sink.finish()
        runner.prime()
        return summary
    }
}

extension ChatAPI {
    /// How a request of this API is refused before its response format is known.
    var errorFormat: (APIError) -> HTTPResponse {
        switch self {
        case .openAI: return { $0.response }
        case .ollamaChat, .ollamaGenerate: return { $0.ollamaResponse }
        }
    }
}

/// OpenAI's chat completion: one JSON object, or server-sent events ending with `[DONE]`.
struct OpenAIFormat: TurnFormat {
    let id: String
    let created: Int
    let model: String
    let includeUsage: Bool

    func error(_ error: APIError) -> HTTPResponse { error.response }

    func streamHead() -> Data { HTTPWire.streamHead() }

    func streamOpening() -> Data { event(chunk(delta: ["role": "assistant", "content": ""])) }

    func streamPiece(_ text: String) -> Data { event(chunk(delta: ["content": text])) }

    func streamClosing(_ o: TurnOutcome) -> Data {
        var last = chunk(delta: [:], finishReason: o.finishReason)
        last["timings"] = timings(o)
        var out = event(last)
        if includeUsage {
            var usageChunk = chunk(delta: [:])
            usageChunk["choices"] = [Any]()
            usageChunk["usage"] = usage(o)
            out.append(event(usageChunk))
        }
        out.append(HTTPWire.doneEvent)
        return out
    }

    func streamError(_ error: APIError) -> Data {
        var out = event(error.object)
        out.append(HTTPWire.doneEvent)
        return out
    }

    func whole(_ o: TurnOutcome) -> HTTPResponse {
        .json([
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "system_fingerprint": "tensorfold-iphone",
            "choices": [[
                "index": 0,
                "message": ["role": "assistant", "content": o.text],
                "logprobs": NSNull(),
                "finish_reason": o.finishReason,
            ] as [String: Any]],
            "usage": usage(o),
            "timings": timings(o),
        ])
    }

    private func event(_ object: [String: Any]) -> Data { HTTPWire.event(JSONOut.data(object)) }

    private func usage(_ o: TurnOutcome) -> [String: Any] {
        ["prompt_tokens": o.promptTokens, "completion_tokens": o.generatedTokens, "total_tokens": o.promptTokens + o.generatedTokens]
    }

    /// llama.cpp's server reports these with every answer.
    private func timings(_ o: TurnOutcome) -> [String: Any] {
        [
            "cache_n": o.promptTokens - o.promptTokensRead,
            "prompt_n": o.promptTokensRead,
            "prompt_ms": o.prefillSeconds * 1000,
            "prompt_per_second": o.prefillTokensPerSecond,
            "predicted_n": o.generatedTokens,
            "predicted_ms": o.decodeSeconds * 1000,
            "predicted_per_second": o.decodeTokensPerSecond,
        ]
    }

    func chunk(delta: [String: Any], finishReason: String? = nil) -> [String: Any] {
        [
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": "tensorfold-iphone",
            "choices": [[
                "index": 0,
                "delta": delta,
                "logprobs": NSNull(),
                "finish_reason": finishReason.map { $0 as Any } ?? NSNull(),
            ] as [String: Any]],
        ]
    }
}

public func randomHex(_ bytes: Int) -> String {
    var generator = SystemRandomNumberGenerator()
    return (0..<bytes).map { _ in String(format: "%02x", UInt8.random(in: 0...255, using: &generator)) }.joined()
}
