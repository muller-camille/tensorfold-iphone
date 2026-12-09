import Foundation

// Ollama's own API, next to the OpenAI one, so Ollama clients (the `ollama` command, its Python and JavaScript
// libraries, Open WebUI, Enchanted, ...) can use the phone. Base URL: http://PHONE:8080, no /v1.

/// The model as Ollama's list, show and ps routes describe it.
public struct ModelDetails: Equatable, Sendable {
    public var family: String
    public var parameterSize: String
    public var quantization: String
    public var format: String
    public var sizeBytes: Int64
    public var modifiedAt: Date

    public init(family: String = "", parameterSize: String = "", quantization: String = "", format: String = "safetensors",
                sizeBytes: Int64 = 0, modifiedAt: Date = Date(timeIntervalSince1970: 0)) {
        self.family = family
        self.parameterSize = parameterSize
        self.quantization = quantization
        self.format = format
        self.sizeBytes = sizeBytes
        self.modifiedAt = modifiedAt
    }
}

/// An Ollama `POST /api/chat` or `POST /api/generate` body, reduced to what the phone engine can honour.
///
/// Honoured: `messages` (text), or `prompt` and `system`; `stream` (on unless false, as in Ollama);
/// `options.temperature`, `options.num_predict`, `options.stop`. Ignored: `model` (one model is loaded), `keep_alive`,
/// `tools`, `think`, `context` and the other options. Refused with 400: images, `format` (structured output), `raw`,
/// `suffix`, `template`, `tool` messages.
public struct OllamaRequest: Equatable, Sendable {
    public var model: String?
    /// nil: a request with nothing to say, Ollama's way to load a model.
    public var turn: TurnRequest?

    public static func decode(_ body: Data, generate: Bool) throws -> OllamaRequest {
        if generate {
            let wire = try decodeBody(GenerateWire.self, body)
            try refuse(format: wire.format)
            if wire.raw == true {
                throw APIError.badRequest("raw prompts are not supported: the phone engine applies the model's chat template itself")
            }
            if let suffix = wire.suffix, !suffix.isEmpty { throw APIError.badRequest("suffix (fill in the middle) is not supported") }
            if let template = wire.template, !template.isEmpty { throw APIError.badRequest("a custom template is not supported") }
            if let images = wire.images, !images.isEmpty { throw APIError.badRequest("images are not supported: the model reads text only") }
            let prompt = wire.prompt ?? ""
            guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return OllamaRequest(model: wire.model, turn: nil)
            }
            var messages: [APIMessage] = []
            if let system = wire.system, !system.isEmpty { messages.append(APIMessage(.system, system)) }
            messages.append(APIMessage(.user, prompt))
            return OllamaRequest(model: wire.model, turn: try turn(messages, stream: wire.stream, options: wire.options))
        }

        let wire = try decodeBody(ChatWire.self, body)
        try refuse(format: wire.format)
        guard let list = wire.messages, !list.isEmpty else { return OllamaRequest(model: wire.model, turn: nil) }
        var messages: [APIMessage] = []
        for (i, m) in list.enumerated() {
            if let images = m.images, !images.isEmpty {
                throw APIError.badRequest("messages.\(i): images are not supported: the model reads text only")
            }
            let role: APIMessage.Role
            switch m.role {
            case "system", "developer": role = .system
            case "user": role = .user
            case "assistant": role = .assistant
            default: throw APIError.badRequest("messages.\(i): the role '\(m.role)' is not supported (system, user and assistant are)")
            }
            messages.append(APIMessage(role, m.content ?? ""))
        }
        return OllamaRequest(model: wire.model, turn: try turn(messages, stream: wire.stream, options: wire.options))
    }

    private static func turn(_ messages: [APIMessage], stream: Bool?, options: Options?) throws -> TurnRequest {
        // -1 (no limit) and -2 (fill the context) both get the server's default reply length.
        let limit = options?.num_predict.flatMap { $0 < 0 ? nil : $0 }
        if let limit, limit < 1 { throw APIError.badRequest("num_predict must be at least 1, or -1") }
        if let t = options?.temperature, t < 0 { throw APIError.badRequest("temperature must not be negative") }
        return TurnRequest(messages: messages, stream: stream ?? true, maxTokens: limit,
                           temperature: options?.temperature.map { Float($0) },
                           stop: options?.stop?.values.filter { !$0.isEmpty } ?? [])
    }

    private static func refuse(format: FormatField?) throws {
        if format?.requested == true {
            throw APIError.badRequest("format (structured output) is not supported: the phone engine cannot constrain its output")
        }
    }

    private struct ChatWire: Decodable {
        var model: String?
        var messages: [Message]?
        var stream: Bool?
        var options: Options?
        var format: FormatField?
    }

    private struct Message: Decodable {
        var role: String
        var content: String?
        var images: [String]?
    }

    private struct GenerateWire: Decodable {
        var model: String?
        var prompt: String?
        var system: String?
        var suffix: String?
        var images: [String]?
        var stream: Bool?
        var raw: Bool?
        var template: String?
        var options: Options?
        var format: FormatField?
    }

    private struct Options: Decodable {
        var temperature: Double?
        var num_predict: Int?
        var stop: StopField?
    }

    /// `format` is "json" or a JSON schema; an empty string asks for nothing.
    private struct FormatField: Decodable {
        let requested: Bool

        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if c.decodeNil() {
                requested = false
            } else if let s = try? c.decode(String.self) {
                requested = !s.isEmpty
            } else {
                requested = true
            }
        }
    }
}

/// Ollama's answer: one JSON object, or one JSON object per line (`application/x-ndjson`), the last with
/// `"done": true` and the timings in nanoseconds.
struct OllamaFormat: TurnFormat {
    /// `/api/generate` (a `response` field) rather than `/api/chat` (a `message`).
    let generate: Bool
    let model: String

    func error(_ error: APIError) -> HTTPResponse { error.ollamaResponse }

    func streamHead() -> Data {
        HTTPWire.head(status: 200, headers: [("Content-Type", "application/x-ndjson"), ("Transfer-Encoding", "chunked")])
    }

    func streamOpening() -> Data { Data() }

    func streamPiece(_ text: String) -> Data { line(part(text, done: false)) }

    func streamClosing(_ outcome: TurnOutcome) -> Data { line(final(outcome, text: "")) }

    func streamError(_ error: APIError) -> Data { line(["error": error.message]) }

    func whole(_ outcome: TurnOutcome) -> HTTPResponse { .json(final(outcome, text: outcome.text)) }

    /// The answer to a request with nothing to say.
    func loaded() -> HTTPResponse {
        var object = part("", done: true)
        object["done_reason"] = "load"
        return .json(object)
    }

    private func part(_ text: String, done: Bool) -> [String: Any] {
        var object: [String: Any] = ["model": model, "created_at": OllamaInfo.timestamp(), "done": done]
        if generate {
            object["response"] = text
        } else {
            object["message"] = ["role": "assistant", "content": text]
        }
        return object
    }

    private func final(_ o: TurnOutcome, text: String) -> [String: Any] {
        var object = part(text, done: true)
        object["done_reason"] = o.finishReason
        object["total_duration"] = Self.nanoseconds(o.totalSeconds)
        object["load_duration"] = 0
        // Like Ollama: the prompt tokens actually read, so count over duration is the reading rate.
        object["prompt_eval_count"] = o.promptTokensRead
        object["prompt_eval_duration"] = Self.nanoseconds(o.prefillSeconds)
        object["eval_count"] = o.generatedTokens
        object["eval_duration"] = Self.nanoseconds(o.decodeSeconds)
        return object
    }

    private func line(_ object: [String: Any]) -> Data {
        var data = JSONOut.data(object)
        data.append(10)
        return HTTPWire.chunk(data)
    }

    static func nanoseconds(_ seconds: Double) -> Int { Int((seconds * 1e9).rounded()) }
}

/// The bodies of Ollama's model routes: version, tags, show, ps.
enum OllamaInfo {
    /// The Ollama release that was current when these routes were written (December 2026), for clients that check
    /// for a minimum version. Features beyond these routes are refused with a clear error, whatever this says.
    static let version = "0.40.21"

    static func timestamp(_ date: Date = Date()) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: date)
    }

    static func details(_ d: ModelDetails) -> [String: Any] {
        [
            "parent_model": "",
            "format": d.format,
            "family": d.family,
            "families": d.family.isEmpty ? [String]() : [d.family],
            "parameter_size": d.parameterSize,
            "quantization_level": d.quantization,
        ]
    }

    static func model(_ name: String, _ d: ModelDetails) -> [String: Any] {
        [
            "name": name,
            "model": name,
            "modified_at": timestamp(d.modifiedAt),
            "size": d.sizeBytes,
            "digest": "",
            "details": details(d),
        ]
    }

    static func tags(_ name: String, _ d: ModelDetails) -> [String: Any] {
        ["models": name.isEmpty ? [[String: Any]]() : [model(name, d)]]
    }

    static func running(_ name: String, _ d: ModelDetails, ready: Bool) -> [String: Any] {
        guard ready, !name.isEmpty else { return ["models": [[String: Any]]()] }
        var entry = model(name, d)
        entry.removeValue(forKey: "modified_at")
        // Loaded until the app closes it.
        entry["expires_at"] = "2099-01-01T00:00:00Z"
        entry["size_vram"] = 0
        return ["models": [entry]]
    }

    static func show(_ name: String, _ d: ModelDetails, contextTokens: Int) -> [String: Any] {
        let arch = d.family.isEmpty ? "unknown" : d.family
        return [
            "modelfile": "# \(name), served by TensorFold on iPhone\nFROM \(name)\n",
            "parameters": "",
            "template": "",
            "details": details(d),
            "model_info": [
                "general.architecture": arch,
                "general.basename": name,
                "\(arch).context_length": contextTokens,
            ] as [String: Any],
            "capabilities": ["completion"],
            "modified_at": timestamp(d.modifiedAt),
        ]
    }
}
