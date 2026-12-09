import Foundation

// The small part of HTTP/1.1 the API server needs: read one request per connection, answer, close.
// No Network.framework and no engine here, so `swift test` runs it on any machine.

/// One HTTP/1.1 request as the API server reads it.
public struct HTTPRequest: Equatable, Sendable {
    public var method: String
    /// The target's path, without its query.
    public var path: String
    public var query: String
    /// Header names lowercased; a repeated header keeps its last value.
    public var headers: [String: String]
    public var body: Data

    public init(method: String, path: String, query: String = "", headers: [String: String] = [:], body: Data = Data()) {
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.body = body
    }

    public func header(_ name: String) -> String? { headers[name.lowercased()] }
}

public enum HTTPParseResult: Equatable {
    /// More bytes are needed. `expectsContinue`: the head is complete and asks for `100 Continue` before its body.
    case incomplete(expectsContinue: Bool)
    case complete(HTTPRequest, consumed: Int)
    case invalid(status: Int, reason: String)
}

public enum HTTPRequestParser {
    public static let maxHeadBytes = 32 * 1024
    private static let crlf: [UInt8] = [13, 10]
    private static let headEnd: [UInt8] = [13, 10, 13, 10]

    /// Reads one request from the start of `bytes`, whatever has arrived of it so far.
    public static func parse(_ bytes: [UInt8], maxBodyBytes: Int) -> HTTPParseResult {
        guard let end = find(headEnd, in: bytes, from: 0) else {
            return bytes.count > maxHeadBytes
                ? .invalid(status: 431, reason: "request head too large")
                : .incomplete(expectsContinue: false)
        }
        guard end <= maxHeadBytes else { return .invalid(status: 431, reason: "request head too large") }
        let head = String(decoding: bytes[0..<end], as: UTF8.self)
        var lines = head.components(separatedBy: "\r\n")
        let requestLine = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: true)
        guard requestLine.count == 3, requestLine[2].hasPrefix("HTTP/1.") else {
            return .invalid(status: 400, reason: "malformed request line")
        }
        var headers: [String: String] = [:]
        for line in lines where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else { return .invalid(status: 400, reason: "malformed header line") }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            guard !name.isEmpty else { return .invalid(status: 400, reason: "malformed header line") }
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let target = String(requestLine[1])
        let parts = target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)
        var request = HTTPRequest(
            method: String(requestLine[0]).uppercased(),
            path: String(parts[0]),
            query: parts.count > 1 ? String(parts[1]) : "",
            headers: headers
        )
        let bodyStart = end + headEnd.count
        let expects = headers["expect"]?.lowercased() == "100-continue"

        if let coding = headers["transfer-encoding"] {
            guard coding.lowercased().split(separator: ",").last?.trimmingCharacters(in: .whitespaces) == "chunked" else {
                return .invalid(status: 501, reason: "unsupported transfer encoding")
            }
            switch decodeChunked(bytes, from: bodyStart, maxBodyBytes: maxBodyBytes) {
            case .incomplete: return .incomplete(expectsContinue: expects)
            case .invalid(let status, let reason): return .invalid(status: status, reason: reason)
            case .complete(let body, let consumed):
                request.body = Data(body)
                return .complete(request, consumed: consumed)
            }
        }

        var length = 0
        if let raw = headers["content-length"] {
            guard let n = Int(raw), n >= 0 else { return .invalid(status: 400, reason: "bad Content-Length") }
            length = n
        }
        guard length <= maxBodyBytes else { return .invalid(status: 413, reason: "request body too large") }
        guard bytes.count - bodyStart >= length else { return .incomplete(expectsContinue: expects) }
        request.body = Data(bytes[bodyStart..<(bodyStart + length)])
        return .complete(request, consumed: bodyStart + length)
    }

    private enum Chunked {
        case incomplete
        case invalid(Int, String)
        case complete([UInt8], Int)
    }

    private static func decodeChunked(_ bytes: [UInt8], from start: Int, maxBodyBytes: Int) -> Chunked {
        var body: [UInt8] = []
        var at = start
        while true {
            guard let lineEnd = find(crlf, in: bytes, from: at) else { return .incomplete }
            let sizeText = String(decoding: bytes[at..<lineEnd], as: UTF8.self)
                .split(separator: ";", maxSplits: 1).first.map(String.init)?.trimmingCharacters(in: .whitespaces) ?? ""
            guard let size = Int(sizeText, radix: 16), size >= 0 else { return .invalid(400, "bad chunk size") }
            at = lineEnd + 2
            if size == 0 {
                // Optional trailer lines, then the blank line that ends the body.
                if bytes.count >= at + 2, bytes[at] == 13, bytes[at + 1] == 10 { return .complete(body, at + 2) }
                guard let trailerEnd = find(headEnd, in: bytes, from: at) else { return .incomplete }
                return .complete(body, trailerEnd + 4)
            }
            guard body.count + size <= maxBodyBytes else { return .invalid(413, "request body too large") }
            guard bytes.count >= at + size + 2 else { return .incomplete }
            body.append(contentsOf: bytes[at..<(at + size)])
            guard bytes[at + size] == 13, bytes[at + size + 1] == 10 else { return .invalid(400, "bad chunk") }
            at += size + 2
        }
    }

    static func find(_ needle: [UInt8], in hay: [UInt8], from: Int) -> Int? {
        guard needle.count > 0, hay.count >= needle.count, from <= hay.count - needle.count else { return nil }
        var i = from
        let last = hay.count - needle.count
        while i <= last {
            if hay[i] == needle[0] {
                var j = 1
                while j < needle.count && hay[i + j] == needle[j] { j += 1 }
                if j == needle.count { return i }
            }
            i += 1
        }
        return nil
    }
}

/// A complete response, written in one go and followed by closing the connection.
public struct HTTPResponse: Sendable {
    public var status: Int
    public var headers: [(String, String)]
    public var body: Data
    /// The answer to a HEAD request: the head, with the body's length, and no body.
    public var omitsBody = false

    public init(status: Int, headers: [(String, String)] = [], body: Data = Data()) {
        self.status = status
        self.headers = headers
        self.body = body
    }

    public static func json(status: Int = 200, _ object: Any) -> HTTPResponse {
        HTTPResponse(status: status, headers: [("Content-Type", "application/json")], body: JSONOut.data(object))
    }

    public func serialized() -> Data {
        var all = headers
        all.append(("Content-Length", String(body.count)))
        var out = HTTPWire.head(status: status, headers: all)
        if !omitsBody { out.append(body) }
        return out
    }
}

public enum HTTPWire {
    /// Sent with every response. One request per connection keeps the server simple; clients reconnect.
    public static let commonHeaders: [(String, String)] = [
        ("Server", "TensorFold-iPhone"),
        ("Connection", "close"),
        ("Access-Control-Allow-Origin", "*"),
    ]

    public static let continue100 = Data("HTTP/1.1 100 Continue\r\n\r\n".utf8)
    public static let lastChunk = Data("0\r\n\r\n".utf8)

    public static func head(status: Int, headers: [(String, String)]) -> Data {
        var text = "HTTP/1.1 \(status) \(reason(status))\r\n"
        for (name, value) in commonHeaders + headers { text += "\(name): \(value)\r\n" }
        text += "\r\n"
        return Data(text.utf8)
    }

    /// The head of a streamed (`text/event-stream`, chunked) answer.
    public static func streamHead() -> Data {
        head(status: 200, headers: [
            ("Content-Type", "text/event-stream"),
            ("Cache-Control", "no-cache"),
            ("Transfer-Encoding", "chunked"),
        ])
    }

    /// One chunk of a chunked body.
    public static func chunk(_ data: Data) -> Data {
        guard !data.isEmpty else { return Data() }
        var out = Data((String(data.count, radix: 16) + "\r\n").utf8)
        out.append(data)
        out.append(contentsOf: [13, 10])
        return out
    }

    /// One server-sent event carrying `json`, as one chunk.
    public static func event(_ json: Data) -> Data {
        var line = Data("data: ".utf8)
        line.append(json)
        line.append(contentsOf: Array("\n\n".utf8))
        return chunk(line)
    }

    public static let doneEvent = chunk(Data("data: [DONE]\n\n".utf8))

    public static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 408: return "Request Timeout"
        case 413: return "Payload Too Large"
        case 431: return "Request Header Fields Too Large"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 503: return "Service Unavailable"
        default: return "Status \(status)"
        }
    }
}

enum JSONOut {
    static func data(_ object: Any) -> Data {
        (try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes])) ?? Data("{}".utf8)
    }
}
