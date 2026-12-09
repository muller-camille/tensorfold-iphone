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

/// Serves `POST /v1/chat/completions` on the one engine conversation. Not thread-safe: call it from the engine's
/// serial queue only, which also makes requests wait their turn.
/// `@unchecked Sendable`: it is handed to the engine's serial queue and used from there only.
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
    public func handle(body: Data, runner: ChatEngineRunner, sink: ResponseSink,
                       id: String = "chatcmpl-" + randomHex(12),
                       created: Int = Int(Date().timeIntervalSince1970)) -> ServedSummary {
        var summary = ServedSummary()
        func fail(_ error: APIError) -> ServedSummary {
            sink.write(error.response.serialized())
            sink.finish()
            summary.status = error.status
            summary.error = error.message
            return summary
        }

        let request: ChatRequest
        let plan: TurnPlan
        do {
            request = try ChatRequest.decode(body)
            plan = try mirror.plan(for: request.messages, reuse: request.cachePrompt)
        } catch let error as APIError {
            return fail(error)
        } catch {
            return fail(.badRequest(String(describing: error)))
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
        let model = settings.modelID

        if plan.restart {
            mirror.clear()
            if !engineFresh {
                if let why = runner.reset() {
                    return fail(APIError(status: 500, message: "engine reset failed: \(why)", type: "server_error"))
                }
                engineFresh = true
            }
        }
        summary.reused = !plan.restart

        var filter = StopSequenceFilter(stops: request.stop)
        var clientLeft = false
        if request.stream {
            sink.write(HTTPWire.streamHead())
            sink.write(HTTPWire.event(JSONOut.data(Self.chunk(id, created, model, delta: ["role": "assistant", "content": ""]))))
        }
        let onPiece: (String) -> Bool = { piece in
            if filter.hit || clientLeft { return true }
            let out = filter.feed(piece)
            if request.stream, !out.isEmpty {
                if !sink.write(HTTPWire.event(JSONOut.data(Self.chunk(id, created, model, delta: ["content": out])))) {
                    clientLeft = true
                }
            }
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
        if request.stream, !tail.isEmpty, !clientLeft {
            sink.write(HTTPWire.event(JSONOut.data(Self.chunk(id, created, model, delta: ["content": tail]))))
        }
        summary.clientLeft = clientLeft

        guard result.rc == 0 else {
            let error: APIError
            if result.errorName == "ContextFull" {
                // Nothing changed in the engine: the mirror still describes it.
                error = APIError(status: 400,
                                 message: "the conversation plus max_tokens (\(maxTokens)) does not fit in the \(context)-token context: start a new conversation or ask for fewer tokens",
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
                sink.write(HTTPWire.event(JSONOut.data(error.object)))
                sink.write(HTTPWire.doneEvent)
                sink.write(HTTPWire.lastChunk)
                sink.finish()
            } else {
                sink.write(error.response.serialized())
                sink.finish()
            }
            return summary
        }

        // The engine keeps the reply even when it was cut short; the mirror keeps what the client was sent.
        engineFresh = false
        mirror.commit(plan, reply: filter.emitted)

        let generated = result.generatedTokens
        let endedOnStopToken = !filter.hit && !clientLeft && generated < maxTokens
        let finishReason = filter.hit || endedOnStopToken ? "stop" : "length"
        // The stream holds the prompt, the reply's tokens and the closing ids; the stop token is counted in
        // `generated` but never fed, while a reply cut short has its last token and <|im_end|> waiting.
        let promptTokens = max(result.promptTokensRead, result.contextTokens - generated - (endedOnStopToken ? 0 : 1))
        let usage: [String: Any] = ["prompt_tokens": promptTokens, "completion_tokens": generated, "total_tokens": promptTokens + generated]
        let timings: [String: Any] = [
            "cache_n": promptTokens - result.promptTokensRead,
            "prompt_n": result.promptTokensRead,
            "prompt_ms": result.prefillSeconds * 1000,
            "prompt_per_second": result.prefillTokensPerSecond,
            "predicted_n": generated,
            "predicted_ms": result.decodeSeconds * 1000,
            "predicted_per_second": result.decodeTokensPerSecond,
        ]
        summary.finishReason = finishReason
        summary.promptTokens = promptTokens
        summary.promptTokensRead = result.promptTokensRead
        summary.generatedTokens = generated
        summary.prefillTokensPerSecond = result.prefillTokensPerSecond
        summary.decodeTokensPerSecond = result.decodeTokensPerSecond

        if request.stream {
            if !clientLeft {
                var last = Self.chunk(id, created, model, delta: [:], finishReason: finishReason)
                last["timings"] = timings
                sink.write(HTTPWire.event(JSONOut.data(last)))
                if request.includeUsage {
                    var usageChunk = Self.chunk(id, created, model, delta: [:])
                    usageChunk["choices"] = [Any]()
                    usageChunk["usage"] = usage
                    sink.write(HTTPWire.event(JSONOut.data(usageChunk)))
                }
                sink.write(HTTPWire.doneEvent)
                sink.write(HTTPWire.lastChunk)
            }
            sink.finish()
        } else {
            let object: [String: Any] = [
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "system_fingerprint": "tensorfold-iphone",
                "choices": [[
                    "index": 0,
                    "message": ["role": "assistant", "content": filter.emitted],
                    "logprobs": NSNull(),
                    "finish_reason": finishReason,
                ] as [String: Any]],
                "usage": usage,
                "timings": timings,
            ]
            if !clientLeft { sink.write(HTTPResponse.json(object).serialized()) }
            sink.finish()
        }
        runner.prime()
        return summary
    }

    static func chunk(_ id: String, _ created: Int, _ model: String, delta: [String: Any], finishReason: String? = nil) -> [String: Any] {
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
