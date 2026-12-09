import Foundation

public enum APIRoute: Equatable, Sendable {
    case root, health, models, chatCompletions, rawCompletions, preflight
}

/// Everything about a request that needs no engine: routing, the API key, health, the model list. Routes and the key
/// rule follow TensorFold's desktop server (`tensorfold serve`): `/health` and `/` stay open, everything else needs
/// `Authorization: Bearer KEY` (or `x-api-key: KEY`) when a key is set.
public struct APIFrontDesk: Sendable {
    public enum Action {
        case respond(HTTPResponse)
        /// A chat completion: the body goes to `ChatCompletionService` on the engine's queue.
        case chat(Data)
    }

    /// nil: no key needed.
    public var apiKey: String?
    public var modelID: String
    public var contextTokens: Int
    /// A model is loaded and the server may take chat requests.
    public var ready: Bool

    public init(apiKey: String?, modelID: String, contextTokens: Int, ready: Bool) {
        self.apiKey = apiKey
        self.modelID = modelID
        self.contextTokens = contextTokens
        self.ready = ready
    }

    public func handle(_ request: HTTPRequest) -> Action {
        let route: APIRoute
        switch Self.route(request) {
        case .success(let r): route = r
        case .failure(let error): return .respond(error.response)
        }
        if route == .preflight {
            return .respond(HTTPResponse(status: 204, headers: [
                ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                ("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key"),
                ("Access-Control-Max-Age", "86400"),
            ]))
        }
        if route != .root, route != .health, let key = apiKey, !Self.authorized(request, key: key) {
            var response = APIError(status: 401, message: "missing or wrong API key: send 'Authorization: Bearer KEY'",
                                    type: "authentication_error", code: "invalid_api_key").response
            response.headers.append(("WWW-Authenticate", "Bearer"))
            return .respond(response)
        }
        switch route {
        case .root:
            return .respond(.json([
                "name": "TensorFold for iPhone",
                "model": modelID,
                "ready": ready,
                "endpoints": ["GET /health", "GET /v1/models", "POST /v1/chat/completions"],
            ]))
        case .health:
            return .respond(ready
                ? .json(["status": "ok"])
                : .json(status: 503, ["error": ["code": 503, "message": "Loading model", "type": "unavailable_error"] as [String: Any]]))
        case .models:
            return .respond(.json([
                "object": "list",
                "data": [[
                    "id": modelID,
                    "object": "model",
                    "created": 0,
                    "owned_by": "tensorfold",
                    "context_length": contextTokens,
                ] as [String: Any]],
            ]))
        case .rawCompletions:
            return .respond(APIError(status: 501,
                                     message: "raw text completion is not available: the phone engine runs chat turns only. Use POST /v1/chat/completions",
                                     type: "invalid_request_error", code: "unsupported_endpoint").response)
        case .chatCompletions:
            guard ready else {
                return .respond(APIError(status: 503, message: "the model is not loaded yet", type: "unavailable_error").response)
            }
            return .chat(request.body)
        case .preflight:
            return .respond(HTTPResponse(status: 204))
        }
    }

    static let table: [String: (APIRoute, Set<String>)] = [
        "/": (.root, ["GET"]),
        "/health": (.health, ["GET"]),
        "/v1/health": (.health, ["GET"]),
        "/v1/models": (.models, ["GET"]),
        "/models": (.models, ["GET"]),
        "/v1/chat/completions": (.chatCompletions, ["POST"]),
        "/chat/completions": (.chatCompletions, ["POST"]),
        "/v1/completions": (.rawCompletions, ["POST"]),
        "/completions": (.rawCompletions, ["POST"]),
        "/completion": (.rawCompletions, ["POST"]),
    ]

    static func route(_ request: HTTPRequest) -> Result<APIRoute, APIError> {
        if request.method == "OPTIONS" { return .success(.preflight) }
        var path = request.path
        while path.count > 1, path.hasSuffix("/") { path.removeLast() }
        guard let (route, methods) = table[path] else {
            return .failure(APIError(status: 404, message: "no such route: \(request.method) \(request.path)", code: "not_found"))
        }
        guard methods.contains(request.method) else {
            return .failure(APIError(status: 405, message: "\(request.method) is not allowed on \(path)", code: "method_not_allowed"))
        }
        return .success(route)
    }

    static func authorized(_ request: HTTPRequest, key: String) -> Bool {
        var offered: [String] = []
        if let auth = request.header("authorization") {
            let parts = auth.split(separator: " ", maxSplits: 1)
            if parts.count == 2, parts[0].lowercased() == "bearer" {
                offered.append(parts[1].trimmingCharacters(in: .whitespaces))
            }
        }
        if let k = request.header("x-api-key") { offered.append(k) }
        return offered.contains { constantTimeEqual($0, key) }
    }

    static func constantTimeEqual(_ a: String, _ b: String) -> Bool {
        let x = Array(a.utf8), y = Array(b.utf8)
        var diff: UInt8 = x.count == y.count ? 0 : 1
        for i in 0..<max(x.count, y.count) {
            diff |= (i < x.count ? x[i] : 0) ^ (i < y.count ? y[i] : 0)
        }
        return diff == 0
    }

    /// A new key: "tf-" and 32 random URL-safe characters.
    public static func makeKey() -> String {
        var generator = SystemRandomNumberGenerator()
        let bytes = (0..<24).map { _ in UInt8.random(in: 0...255, using: &generator) }
        let b64 = Data(bytes).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
        return "tf-" + b64
    }
}
