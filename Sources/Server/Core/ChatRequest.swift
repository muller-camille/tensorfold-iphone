import Foundation

/// An error in the OpenAI shape: `{"error": {"message", "type", "code", "param"}}` with an HTTP status.
public struct APIError: Error, Equatable, Sendable {
    public var status: Int
    public var message: String
    public var type: String
    public var code: String?

    public init(status: Int, message: String, type: String = "invalid_request_error", code: String? = nil) {
        self.status = status
        self.message = message
        self.type = type
        self.code = code
    }

    public var object: [String: Any] {
        ["error": ["message": message, "type": type, "code": code.map { $0 as Any } ?? NSNull(), "param": NSNull()] as [String: Any]]
    }

    public var response: HTTPResponse { .json(status: status, object) }

    /// Ollama's error shape: `{"error": "..."}`.
    public var ollamaResponse: HTTPResponse { .json(status: status, ["error": message]) }

    static func badRequest(_ message: String, code: String? = nil) -> APIError {
        APIError(status: 400, message: message, code: code)
    }
}

/// One chat message after decoding: text only. `developer` arrives as `system`.
public struct APIMessage: Equatable, Sendable {
    public enum Role: String, Sendable { case system, user, assistant }
    public var role: Role
    public var content: String

    public init(_ role: Role, _ content: String) {
        self.role = role
        self.content = content
    }
}

/// A `POST /v1/chat/completions` body, reduced to what the phone engine can honour.
///
/// Honoured: `messages` (text), `stream`, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens` /
/// llama.cpp's `n_predict`, `temperature`, `stop`, llama.cpp's `cache_prompt`. Ignored: `model` (one model is loaded),
/// `top_p`, `top_k`, `seed`, penalties, `tools`: the engine samples with top-k 20 and top-p 0.95 and has no tool calls.
/// Refused with 400: images and other non-text parts, `tool` messages, `n` above 1.
public struct ChatRequest: Equatable, Sendable {
    public var model: String?
    public var messages: [APIMessage]
    public var stream: Bool
    public var includeUsage: Bool
    public var maxTokens: Int?
    public var temperature: Float?
    public var stop: [String]
    /// llama.cpp's `cache_prompt`: false asks for the conversation to be read again from the start.
    public var cachePrompt: Bool

    public var turn: TurnRequest {
        TurnRequest(messages: messages, stream: stream, maxTokens: maxTokens, temperature: temperature, stop: stop,
                    cachePrompt: cachePrompt)
    }

    public static func decode(_ body: Data) throws -> ChatRequest {
        let wire = try decodeBody(Wire.self, body)
        if let n = wire.n, n != 1 { throw APIError.badRequest("only n = 1 is supported", code: "unsupported_value") }
        guard !wire.messages.isEmpty else { throw APIError.badRequest("'messages' is empty") }
        var messages: [APIMessage] = []
        for (i, m) in wire.messages.enumerated() {
            let role: APIMessage.Role
            switch m.role {
            case "system", "developer": role = .system
            case "user": role = .user
            case "assistant": role = .assistant
            default:
                throw APIError.badRequest("messages.\(i): the role '\(m.role)' is not supported (system, user and assistant are)",
                                          code: "unsupported_value")
            }
            messages.append(APIMessage(role, try m.content?.text(at: i) ?? ""))
        }
        let limit = wire.max_completion_tokens ?? wire.max_tokens ?? wire.n_predict.flatMap { $0 < 0 ? nil : $0 }
        if let limit, limit < 1 { throw APIError.badRequest("max_tokens must be at least 1") }
        if let t = wire.temperature, !(t >= 0 && t <= 2) { throw APIError.badRequest("temperature must be between 0 and 2") }
        return ChatRequest(
            model: wire.model,
            messages: messages,
            stream: wire.stream ?? false,
            includeUsage: wire.stream_options?.include_usage ?? false,
            maxTokens: limit,
            temperature: wire.temperature.map { Float($0) },
            stop: wire.stop?.values.filter { !$0.isEmpty } ?? [],
            cachePrompt: wire.cache_prompt ?? true
        )
    }

    private struct Wire: Decodable {
        var model: String?
        var messages: [WireMessage]
        var stream: Bool?
        var stream_options: StreamOptions?
        var max_tokens: Int?
        var max_completion_tokens: Int?
        var n_predict: Int?
        var temperature: Double?
        var stop: StopField?
        var cache_prompt: Bool?
        var n: Int?
    }

    private struct StreamOptions: Decodable {
        var include_usage: Bool?
    }

    private struct WireMessage: Decodable {
        var role: String
        var content: Content?
    }

    private enum Content: Decodable {
        case text(String)
        case parts([Part])

        struct Part: Decodable {
            var type: String
            var text: String?
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let s = try? c.decode(String.self) {
                self = .text(s)
            } else {
                self = .parts(try c.decode([Part].self))
            }
        }

        func text(at index: Int) throws -> String {
            switch self {
            case .text(let s): return s
            case .parts(let parts):
                var out: [String] = []
                for p in parts {
                    guard p.type == "text", let t = p.text else {
                        throw APIError.badRequest("messages.\(index): only text content is supported, not '\(p.type)'",
                                                  code: "unsupported_value")
                    }
                    out.append(t)
                }
                return out.joined(separator: "\n")
            }
        }
    }
}

/// Decodes a request body, turning decoding errors into a 400 that names the field.
func decodeBody<T: Decodable>(_ type: T.Type, _ body: Data) throws -> T {
    do {
        return try JSONDecoder().decode(type, from: body)
    } catch let error as APIError {
        throw error
    } catch DecodingError.keyNotFound(let key, _) {
        throw APIError.badRequest("missing field '\(key.stringValue)'")
    } catch DecodingError.typeMismatch(_, let context), DecodingError.valueNotFound(_, let context) {
        let path = context.codingPath.map { $0.intValue.map(String.init) ?? $0.stringValue }.joined(separator: ".")
        throw APIError.badRequest("unexpected value at '\(path)'")
    } catch {
        throw APIError.badRequest("the body is not valid JSON")
    }
}

/// A stop sequence or a list of them, as both APIs allow.
enum StopField: Decodable {
    case one(String)
    case many([String])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let s = try? c.decode(String.self) { self = .one(s) } else { self = .many(try c.decode([String].self)) }
    }

    var values: [String] {
        switch self {
        case .one(let s): return [s]
        case .many(let a): return a
        }
    }
}
