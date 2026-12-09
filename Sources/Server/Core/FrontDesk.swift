import Foundation

public enum APIRoute: Equatable, Sendable {
    case root, health, models, chatCompletions, rawCompletions, preflight
    case ollamaVersion, ollamaTags, ollamaRunning, ollamaShow, ollamaChat, ollamaGenerate, ollamaUnsupported
}

/// Everything about a request that needs no engine: routing, the API key, health, the model lists. Routes and the
/// key rule follow TensorFold's desktop server (`tensorfold serve`): `/health`, `/` and Ollama's `/api/version` stay
/// open, everything else needs `Authorization: Bearer KEY` (or `x-api-key: KEY`) when a key is set. Routes under
/// `/api/` answer errors in Ollama's shape, `{"error": "..."}`; the others in OpenAI's.
public struct APIFrontDesk: Sendable {
    public enum Action {
        case respond(HTTPResponse)
        /// A chat turn: the body goes to `ChatCompletionService` on the engine's queue.
        case chat(Data, ChatAPI)
    }

    /// nil: no key needed.
    public var apiKey: String?
    public var modelID: String
    public var contextTokens: Int
    /// A model is loaded and the server may take chat requests.
    public var ready: Bool
    public var details: ModelDetails

    public init(apiKey: String?, modelID: String, contextTokens: Int, ready: Bool, details: ModelDetails = ModelDetails()) {
        self.apiKey = apiKey
        self.modelID = modelID
        self.contextTokens = contextTokens
        self.ready = ready
        self.details = details
    }

    public func handle(_ request: HTTPRequest) -> Action {
        let ollamaPath = request.path.hasPrefix("/api/")
        func refuse(_ error: APIError) -> Action { .respond(ollamaPath ? error.ollamaResponse : error.response) }

        let route: APIRoute
        switch Self.route(request) {
        case .success(let r): route = r
        case .failure(let error): return refuse(error)
        }
        if route == .preflight {
            return .respond(HTTPResponse(status: 204, headers: [
                ("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS"),
                ("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key"),
                ("Access-Control-Max-Age", "86400"),
            ]))
        }
        let open: Set<APIRoute> = [.root, .health, .ollamaVersion]
        if !open.contains(route), let key = apiKey, !Self.authorized(request, key: key) {
            let error = APIError(status: 401, message: "missing or wrong API key: send 'Authorization: Bearer KEY'",
                                 type: "authentication_error", code: "invalid_api_key")
            var response = ollamaPath ? error.ollamaResponse : error.response
            response.headers.append(("WWW-Authenticate", "Bearer"))
            return .respond(response)
        }
        var response: HTTPResponse
        switch route {
        case .chatCompletions, .ollamaChat, .ollamaGenerate:
            guard ready else { return refuse(APIError(status: 503, message: "the model is not loaded yet", type: "unavailable_error")) }
            let api: ChatAPI = route == .chatCompletions ? .openAI : (route == .ollamaChat ? .ollamaChat : .ollamaGenerate)
            return .chat(request.body, api)
        case .root:
            response = .json([
                "name": "TensorFold for iPhone",
                "model": modelID,
                "ready": ready,
                "endpoints": ["GET /health", "GET /v1/models", "POST /v1/chat/completions",
                              "GET /api/tags", "POST /api/show", "POST /api/chat", "POST /api/generate", "GET /api/ps", "GET /api/version"],
            ])
        case .health:
            response = ready
                ? .json(["status": "ok"])
                : .json(status: 503, ["error": ["code": 503, "message": "Loading model", "type": "unavailable_error"] as [String: Any]])
        case .models:
            response = .json([
                "object": "list",
                "data": [[
                    "id": modelID,
                    "object": "model",
                    "created": 0,
                    "owned_by": "tensorfold",
                    "context_length": contextTokens,
                ] as [String: Any]],
            ])
        case .rawCompletions:
            return refuse(APIError(status: 501,
                                   message: "raw text completion is not available: the phone engine runs chat turns only. Use POST /v1/chat/completions",
                                   code: "unsupported_endpoint"))
        case .ollamaVersion:
            response = .json(["version": OllamaInfo.version])
        case .ollamaTags:
            response = .json(OllamaInfo.tags(modelID, details))
        case .ollamaRunning:
            response = .json(OllamaInfo.running(modelID, details, ready: ready))
        case .ollamaShow:
            response = .json(OllamaInfo.show(modelID, details, contextTokens: contextTokens))
        case .ollamaUnsupported:
            return refuse(APIError(status: 501,
                                   message: "\(request.path) is not available on the phone: it serves the one model loaded in the app (no pulling, pushing, creating, copying, deleting or embeddings)",
                                   code: "unsupported_endpoint"))
        case .preflight:
            response = HTTPResponse(status: 204)
        }
        response.omitsBody = request.method == "HEAD"
        return .respond(response)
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
        "/api/version": (.ollamaVersion, ["GET"]),
        "/api/tags": (.ollamaTags, ["GET"]),
        "/api/ps": (.ollamaRunning, ["GET"]),
        "/api/show": (.ollamaShow, ["POST"]),
        "/api/chat": (.ollamaChat, ["POST"]),
        "/api/generate": (.ollamaGenerate, ["POST"]),
        "/api/embed": (.ollamaUnsupported, ["POST"]),
        "/api/embeddings": (.ollamaUnsupported, ["POST"]),
        "/api/pull": (.ollamaUnsupported, ["POST"]),
        "/api/push": (.ollamaUnsupported, ["POST"]),
        "/api/create": (.ollamaUnsupported, ["POST"]),
        "/api/copy": (.ollamaUnsupported, ["POST"]),
        "/api/delete": (.ollamaUnsupported, ["DELETE"]),
    ]

    static func route(_ request: HTTPRequest) -> Result<APIRoute, APIError> {
        if request.method == "OPTIONS" { return .success(.preflight) }
        var path = request.path
        while path.count > 1, path.hasSuffix("/") { path.removeLast() }
        if path.hasPrefix("/api/blobs/") { return .success(.ollamaUnsupported) }
        guard let (route, methods) = table[path] else {
            return .failure(APIError(status: 404, message: "no such route: \(request.method) \(request.path)", code: "not_found"))
        }
        // HEAD wherever GET is: Ollama's command checks that the server is up with `HEAD /`.
        guard methods.contains(request.method) || (request.method == "HEAD" && methods.contains("GET")) else {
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
