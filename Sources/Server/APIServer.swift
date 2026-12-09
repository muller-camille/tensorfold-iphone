import Combine
import Darwin
import Foundation
import Network
import UIKit

/// The phone as a server for the model loaded in the app: other devices on the same network (or on the phone's
/// Personal Hotspot) send it chat requests. Two APIs on one port: OpenAI's, which llama.cpp's `llama-server` and
/// TensorFold's desktop `tensorfold serve` also speak, at `http://PHONE:8080/v1`, and Ollama's at `http://PHONE:8080`.
///
/// It is off until turned on, needs an API key by default, and runs only while the app is in front: iOS does not let
/// a background app use the GPU, so the listener stops when the app leaves the screen and starts again when it
/// returns. The screen stays on while it serves. One engine, one conversation: requests are answered one at a time,
/// in order, and the app's own chat waits until the server is turned off.
@MainActor
final class APIServer: ObservableObject {
    enum State: Equatable {
        case off, starting, listening
        case waiting(String)
        case failed(String)
    }

    struct Address: Identifiable, Hashable {
        let interface: String
        let ip: String
        var id: String { interface + " " + ip }
        var kind: String {
            if interface.hasPrefix("bridge") { return "Personal Hotspot" }
            return interface == "en0" ? "Wi-Fi" : interface
        }
        var baseURL: String { "http://\(ip):\(APIServer.port)/v1" }
        /// Ollama clients take the server without /v1.
        var ollamaURL: String { "http://\(ip):\(APIServer.port)" }
    }

    struct LogLine: Identifiable {
        let id = UUID()
        let time: Date
        let text: String
        let failed: Bool
    }

    /// TensorFold's and llama.cpp's default port. Launch environment `TF_SERVER_PORT` changes it.
    nonisolated static let port: UInt16 = ProcessInfo.processInfo.environment["TF_SERVER_PORT"].flatMap { UInt16($0) } ?? 8080
    nonisolated static let maxBodyBytes = 8 << 20
    private static let keyDefaultsKey = "tf.server.apiKey"
    private static let requireKeyDefaultsKey = "tf.server.requireKey"

    /// The user turned the server on (it may still be starting, waiting for a network or paused in the background).
    @Published private(set) var enabled = false
    @Published private(set) var state: State = .off
    @Published private(set) var addresses: [Address] = []
    @Published private(set) var apiKey: String
    @Published var requireKey: Bool {
        didSet {
            UserDefaults.standard.set(requireKey, forKey: Self.requireKeyDefaultsKey)
            refreshDesk()
        }
    }
    @Published private(set) var log: [LogLine] = []
    @Published private(set) var served = 0
    @Published private(set) var waiting = 0

    private weak var chat: ChatSession?
    private var listener: NWListener?
    private var inBackground = false
    private var retry: Task<Void, Never>?
    private var phaseWatch: AnyCancellable?
    /// The model folder's size and date, read once per folder.
    private var detailsCache: (path: String, details: ModelDetails)?
    private nonisolated let netQueue = DispatchQueue(label: "tensorfold.api.net")
    private nonisolated let desk = LockedBox(APIFrontDesk(apiKey: nil, modelID: "", contextTokens: ChatSession.contextTokens, ready: false))
    private nonisolated let open = LockedBox([ObjectIdentifier: APIConnection]())
    private nonisolated let service = ChatCompletionService(settings: .init(modelID: ""))

    init() {
        let env = ProcessInfo.processInfo.environment
        var key = UserDefaults.standard.string(forKey: Self.keyDefaultsKey) ?? ""
        if key.isEmpty {
            key = APIFrontDesk.makeKey()
            UserDefaults.standard.set(key, forKey: Self.keyDefaultsKey)
        }
        // A key from the launch environment (a headless run) is used as is and not stored.
        apiKey = env["TF_SERVER_KEY"].flatMap { $0.isEmpty ? nil : $0 } ?? key
        requireKey = env["TF_SERVER_OPEN"] == nil && (UserDefaults.standard.object(forKey: Self.requireKeyDefaultsKey) as? Bool ?? true)
    }

    /// Connects to the chat session. Call once (in `onAppear`). Launch environment `TF_SERVER=1` turns the server
    /// on at once, for a headless run.
    func attach(_ chat: ChatSession) {
        guard self.chat == nil else { return }
        self.chat = chat
        phaseWatch = chat.$phase.receive(on: DispatchQueue.main).sink { [weak self] _ in
            Task { @MainActor in self?.refreshDesk() }
        }
        refreshDesk()
        if ProcessInfo.processInfo.environment["TF_SERVER"] == "1" { start() }
    }

    func start() {
        guard !enabled, let chat, chat.phase != .generating else { return }
        enabled = true
        UIApplication.shared.isIdleTimerDisabled = true
        let service = self.service
        chat.setServing(true) { fresh in service.engineChanged(fresh: fresh) }
        refreshDesk()
        openListener()
        EventLog.add("api server on, port \(Self.port), key \(requireKey ? "required" : "not required")")
    }

    func stop() {
        guard enabled else { return }
        enabled = false
        closeListener()
        state = .off
        UIApplication.shared.isIdleTimerDisabled = false
        let service = self.service
        chat?.setServing(false) { fresh in service.engineChanged(fresh: fresh) }
        refreshDesk()
        EventLog.add("api server off after \(served) requests")
    }

    func newKey() {
        apiKey = APIFrontDesk.makeKey()
        UserDefaults.standard.set(apiKey, forKey: Self.keyDefaultsKey)
        refreshDesk()
    }

    /// iOS stops a background app's GPU work, so the server pauses with the app and resumes with it.
    func appActive(_ active: Bool) {
        inBackground = !active
        guard enabled else { return }
        if active {
            refreshAddresses()
            openListener()
        } else {
            closeListener()
            state = .waiting("paused while the app is in the background")
        }
    }

    func refreshAddresses() { addresses = Self.localAddresses() }

    // MARK: Listener

    private func openListener() {
        guard enabled, listener == nil, !inBackground, let port = NWEndpoint.Port(rawValue: Self.port) else { return }
        retry?.cancel()
        state = .starting
        do {
            let parameters = NWParameters.tcp
            parameters.allowLocalEndpointReuse = true
            let l = try NWListener(using: parameters, on: port)
            l.stateUpdateHandler = { [weak self, weak l] state in
                guard let l else { return }
                Task { @MainActor in self?.listenerChanged(state, l) }
            }
            l.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
            l.start(queue: netQueue)
            listener = l
        } catch {
            state = .failed("port \(Self.port): \(error.localizedDescription)")
        }
    }

    private func closeListener() {
        retry?.cancel()
        listener?.cancel()
        listener = nil
        // Answers still streaming stop at their next token; requests still waiting are dropped.
        for connection in open.withValue({ Array($0.values) }) { connection.cancel() }
    }

    private func listenerChanged(_ newState: NWListener.State, _ l: NWListener) {
        guard l === listener else { return }
        switch newState {
        case .ready:
            state = .listening
            refreshAddresses()
            print("TF api server listening on port \(Self.port): " + addresses.map(\.baseURL).joined(separator: ", "))
        case .waiting(let error):
            state = .waiting(error.localizedDescription)
        case .failed(let error):
            state = .failed("port \(Self.port): \(error.localizedDescription)")
            EventLog.add("api server listener failed: \(error.localizedDescription)")
            l.cancel()
            listener = nil
            // A network change can take the listener down; try again while the server is on.
            retry = Task { [weak self] in
                try? await Task.sleep(for: .seconds(3))
                guard !Task.isCancelled else { return }
                self?.openListener()
            }
        default:
            break
        }
    }

    private func refreshDesk() {
        guard let chat else { return }
        let ready = enabled && chat.serverActive && chat.phase == .ready
        let modelID = chat.modelID
        let key = requireKey ? apiKey : nil
        let details = modelDetails(chat)
        desk.withValue { desk in
            desk.apiKey = key
            desk.modelID = modelID
            desk.ready = ready
            desk.details = details
        }
    }

    /// What Ollama's model list and show routes report about the model.
    private func modelDetails(_ chat: ChatSession) -> ModelDetails {
        var details: ModelDetails
        switch chat.selectedModel {
        case .qwen4: details = ModelDetails(family: "qwen4", parameterSize: "35B-A3B", quantization: "NVFP4")
        }
        guard let dir = ModelDiscovery.directory(for: chat.selectedModel) else { return details }
        if let cached = detailsCache, cached.path == dir.path { return cached.details }
        let fm = FileManager.default
        var size: Int64 = 0
        let keys: [URLResourceKey] = [.fileSizeKey, .isRegularFileKey]
        if let files = fm.enumerator(at: dir, includingPropertiesForKeys: keys) {
            for case let url as URL in files {
                guard let values = try? url.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else { continue }
                size += Int64(values.fileSize ?? 0)
            }
        }
        details.sizeBytes = size
        let config = dir.appendingPathComponent("config.json").path
        if let date = (try? fm.attributesOfItem(atPath: config))?[.modificationDate] as? Date { details.modifiedAt = date }
        detailsCache = (dir.path, details)
        return details
    }

    // MARK: Requests (network queue)

    private nonisolated func accept(_ nw: NWConnection) {
        let connection = APIConnection(nw, queue: netQueue, maxBodyBytes: Self.maxBodyBytes) { [weak self] request, connection in
            self?.route(request, connection)
        }
        let key = ObjectIdentifier(connection)
        open.withValue { $0[key] = connection }
        connection.onClose = { [weak self] in _ = self?.open.withValue { $0.removeValue(forKey: key) } }
        connection.start()
    }

    private nonisolated func route(_ request: HTTPRequest, _ connection: APIConnection) {
        switch desk.withValue({ $0 }).handle(request) {
        case .respond(let response):
            connection.write(response.serialized())
            connection.finish()
            if response.status >= 400 {
                let line = "\(request.method) \(request.path) → \(response.status)"
                Task { @MainActor [weak self] in self?.note(line, failed: true) }
            }
        case .chat(let body, let api):
            Task { @MainActor [weak self] in self?.runChat(body, api, connection) }
        }
    }

    private func runChat(_ body: Data, _ api: ChatAPI, _ connection: APIConnection) {
        guard let chat, chat.serverActive else {
            connection.write(api.errorFormat(APIError(status: 503, message: "the server is stopping", type: "unavailable_error")).serialized())
            connection.finish()
            return
        }
        waiting += 1
        let service = self.service
        let modelID = chat.modelID
        let context = ChatSession.contextTokens
        let started = Date()
        chat.onEngineQueue { [weak self] engine in
            var summary = ServedSummary()
            if let engine {
                service.settings.modelID = modelID
                summary = service.handle(body: body, api: api, runner: EngineRunner(engine: engine, contextTokens: context), sink: connection)
            } else {
                let error = APIError(status: 503, message: "the model is not loaded", type: "unavailable_error")
                connection.write(api.errorFormat(error).serialized())
                connection.finish()
                summary.api = api
                summary.status = 503
                summary.error = error.message
            }
            let result = summary
            let seconds = Date().timeIntervalSince(started)
            DispatchQueue.main.async { self?.finished(result, seconds: seconds) }
        }
    }

    private func finished(_ s: ServedSummary, seconds: Double) {
        waiting -= 1
        served += 1
        var text = "\(s.api.rawValue) \(s.status)"
        if s.status == 200 {
            text += " · \(s.generatedTokens) tok" + String(format: " %.1f tok/s", s.decodeTokensPerSecond)
            text += " · read \(s.promptTokensRead)" + (s.reused ? " of \(s.promptTokens) (continued)" : "")
            if s.streamed { text += " · stream" }
        } else if let error = s.error {
            text += " · " + error
        }
        if s.clientLeft { text += " · client left" }
        text += String(format: " · %.1f s", seconds)
        note(text, failed: s.status != 200)
        EventLog.add("api " + text)
    }

    private func note(_ text: String, failed: Bool) {
        log.insert(LogLine(time: Date(), text: text, failed: failed), at: 0)
        if log.count > 40 { log.removeLast(log.count - 40) }
    }

    // MARK: Addresses

    /// IPv4 addresses other devices can reach: Wi-Fi, Personal Hotspot, wired.
    nonisolated static func localAddresses() -> [Address] {
        var out: [Address] = []
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return [] }
        defer { freeifaddrs(list) }
        for p in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let flags = Int32(bitPattern: p.pointee.ifa_flags)
            guard let sa = p.pointee.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET),
                  flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0 else { continue }
            let name = String(cString: p.pointee.ifa_name)
            guard name.hasPrefix("en") || name.hasPrefix("bridge") else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 else { continue }
            let ip = String(decoding: host.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            guard !ip.hasPrefix("169.254.") else { continue }
            out.append(Address(interface: name, ip: ip))
        }
        return out.sorted { ($0.interface == "en0" ? 0 : 1, $0.interface) < ($1.interface == "en0" ? 0 : 1, $1.interface) }
    }
}

/// The engine, as the server's chat service drives it.
final class EngineRunner: ChatEngineRunner {
    let engine: TensorFoldEngine
    let contextTokens: Int

    init(engine: TensorFoldEngine, contextTokens: Int) {
        self.engine = engine
        self.contextTokens = contextTokens
    }

    func reset() -> String? {
        do {
            try engine.reset()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    func turn(text: String, maxTokens: Int, temperature: Float, onPiece: @escaping (String) -> Bool) -> EngineTurnResult {
        let s = engine.generate(prompt: text, maxTokens: maxTokens, temperature: temperature, onToken: onPiece)
        return EngineTurnResult(rc: s.rc, errorName: s.errorName, promptTokensRead: s.promptTokens,
                                contextTokens: s.contextTokens, generatedTokens: s.generatedTokens,
                                prefillSeconds: s.prefillSeconds, decodeSeconds: s.decodeSeconds,
                                prefillTokensPerSecond: s.prefillTokPerSec, decodeTokensPerSecond: s.decodeTokPerSec)
    }

    func prime() { _ = engine.prime() }
}

/// One client connection: read one request, answer it, close. Reading happens on the server's network queue;
/// `write` and `finish` may be called from any thread (the engine's queue streams through them).
final class APIConnection: ResponseSink, @unchecked Sendable {
    private let connection: NWConnection
    private let queue: DispatchQueue
    private let maxBodyBytes: Int
    private let onRequest: (HTTPRequest, APIConnection) -> Void
    var onClose: (() -> Void)?

    private let lock = NSLock()
    private var closed = false
    // Touched on `queue` only.
    private var buffer: [UInt8] = []
    private var sentContinue = false
    private var gotRequest = false

    init(_ connection: NWConnection, queue: DispatchQueue, maxBodyBytes: Int, onRequest: @escaping (HTTPRequest, APIConnection) -> Void) {
        self.connection = connection
        self.queue = queue
        self.maxBodyBytes = maxBodyBytes
        self.onRequest = onRequest
    }

    func start() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled: self?.markClosed()
            default: break
            }
        }
        connection.start(queue: queue)
        receive()
        // A client that has not sent a whole request within 30 s is dropped.
        queue.asyncAfter(deadline: .now() + 30) { [weak self] in
            guard let self, !self.gotRequest else { return }
            self.cancel()
        }
    }

    private func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty, !self.gotRequest {
                self.buffer.append(contentsOf: data)
                self.parse()
            }
            // The client closed its side: before a whole request that is the end; after it, the client has gone
            // and the reply stops at its next token (as llama.cpp's server does).
            if isComplete || error != nil {
                if !self.gotRequest { self.cancel() } else { self.markClosed() }
                return
            }
            self.receive()
        }
    }

    private func parse() {
        switch HTTPRequestParser.parse(buffer, maxBodyBytes: maxBodyBytes) {
        case .incomplete(let expectsContinue):
            if expectsContinue, !sentContinue {
                sentContinue = true
                write(HTTPWire.continue100)
            }
        case .complete(let request, _):
            gotRequest = true
            buffer = []
            onRequest(request, self)
        case .invalid(let status, let reason):
            gotRequest = true
            buffer = []
            write(APIError(status: status, message: reason).response.serialized())
            finish()
        }
    }

    var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return closed
    }

    private func markClosed() {
        lock.lock()
        let was = closed
        closed = true
        lock.unlock()
        if !was { onClose?() }
    }

    @discardableResult
    func write(_ data: Data) -> Bool {
        guard !isClosed else { return false }
        connection.send(content: data, completion: .contentProcessed { [weak self] error in
            if error != nil { self?.markClosed() }
        })
        return true
    }

    func finish() {
        connection.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { [weak self] _ in
            self?.cancel()
        })
    }

    func cancel() {
        markClosed()
        connection.cancel()
    }
}

/// A value shared between the main actor and the network queue.
final class LockedBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value

    init(_ value: Value) { self.value = value }

    @discardableResult
    func withValue<T>(_ body: (inout Value) -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body(&value)
    }
}
