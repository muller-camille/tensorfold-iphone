import Darwin
import Foundation
import SwiftUI

struct ChatMessage: Identifiable {
    enum Role { case user, assistant, note }
    let id = UUID()
    let role: Role
    var text: String
}

final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    var isStopped: Bool {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}

/// Small on-device event log, so a problem seen on the phone can be read back over the cable afterwards.
/// It holds what happened and when (turn started, stopped, microphone, voice), never the text of a chat.
/// File: Library/Caches/tf-events.log in the app's container; it starts over when it passes 300 KB.
enum EventLog {
    private static let queue = DispatchQueue(label: "tensorfold.eventlog")
    private static let url = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("tf-events.log")

    static func add(_ text: String) {
        let now = Date()
        queue.async {
            let ms = Int(now.timeIntervalSince1970.truncatingRemainder(dividingBy: 1) * 1000)
            let line = now.ISO8601Format() + String(format: " .%03d ", ms) + text + "\n"
            guard let data = line.data(using: .utf8) else { return }
            let fm = FileManager.default
            if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int, size > 300_000 {
                try? fm.removeItem(at: url)
            }
            if let handle = try? FileHandle(forWritingTo: url) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: data)
            } else {
                try? data.write(to: url)
            }
        }
    }
}

@MainActor
final class ChatSession: ObservableObject {
    enum Phase: Equatable {
        case idle, loading, ready, generating, failed(String)
        var isFailure: Bool { if case .failed = self { return true } else { return false } }
    }

    /// 4096 on 8 GB phones (measured), 8192 on 12 GB ones (see DeviceProfile).
    nonisolated static let contextTokens = DeviceProfile.current.contextTokens
    nonisolated static let replyTokens = 512

    @Published var selectedModel: ModelFamily
    @Published var availableModels: [ModelFamily] = []
    @Published var cacheMB: Int
    @Published var messages: [ChatMessage] = []
    @Published var phase: Phase = .idle
    @Published var status = ""
    @Published var sampling = false
    @Published var checkLines: [String] = []
    @Published var checkMatched = false
    @Published var checking = false
    /// True while the API server owns the engine: the app's own chat waits and nothing reloads the model.
    @Published private(set) var serverActive = false

    private let queue = DispatchQueue(label: "tensorfold.engine.serial", qos: .userInitiated)
    private nonisolated(unsafe) var engine: TensorFoldEngine?
    private var stopFlag: StopFlag?
    private var turnStartedAt = Date.distantPast

    /// Streaming hooks (used by VoiceChat). Called on the main actor.
    var onAssistantPiece: ((String) -> Void)?
    /// Called when a turn starts generating (not for headless benchmark turns).
    var onTurnStart: (() -> Void)?
    /// Headless voice test (launch environment TF_VOICE_TEST): true while an answer is still being spoken.
    var voiceBusy: (() -> Bool)?
    static let voiceTest = ProcessInfo.processInfo.environment["TF_VOICE_TEST"] != nil
    var onAssistantDone: (() -> Void)?

    init() {
        let env = ProcessInfo.processInfo.environment
        let detected = ModelDiscovery.availableFamilies()
        self.availableModels = detected

        let initial: ModelFamily
        if let requested = env["TF_AUTOCHAT_MODEL"]?.lowercased(), let family = ModelFamily(rawValue: requested) {
            initial = family
        } else if env["TF_QWEN4_AUTOCHAT"] != nil {
            initial = .qwen4
        } else if let saved = UserDefaults.standard.string(forKey: "tf.selectedModel"),
                  let family = ModelFamily(rawValue: saved),
                  detected.contains(family) {
            initial = family
        } else {
            initial = detected.first ?? .qwen4
        }

        self.selectedModel = initial
        self.cacheMB = EngineMemory.effectiveCacheMB(for: initial)
        let built = Bundle.main.executablePath.flatMap { try? FileManager.default.attributesOfItem(atPath: $0)[.modificationDate] as? Date }
        EventLog.add("app start, built \(built?.ISO8601Format() ?? "?"), model \(initial.rawValue), \(DeviceProfile.current.summary), context \(Self.contextTokens)")
    }

    private func autochatPrompt() -> String? {
        let env = ProcessInfo.processInfo.environment
        for key in ["TF_AUTOCHAT", "TF_QWEN4_AUTOCHAT"] {
            if let q = env[key], !q.isEmpty { return q }
        }
        return nil
    }

    func switchModel(to family: ModelFamily) {
        guard family != selectedModel, phase != .generating, phase != .loading, !serverActive else { return }
        UserDefaults.standard.set(family.rawValue, forKey: "tf.selectedModel")
        selectedModel = family
        cacheMB = EngineMemory.effectiveCacheMB(for: family)
        messages = []
        checkLines = []
        checkMatched = false
        reload()
    }

    func updateCacheMB(_ newMB: Int) {
        guard !serverActive else { return }
        UserDefaults.standard.set(newMB, forKey: selectedModel.cacheDefaultsKey)
        cacheMB = EngineMemory.effectiveCacheMB(for: selectedModel, requestedMB: newMB)
        if phase == .ready || phase.isFailure {
            reload()
        }
    }

    func reload() {
        guard phase != .generating, phase != .loading, !serverActive else { return }
        let old = engine
        engine = nil
        phase = .idle
        queue.async {
            old?.close()
            DispatchQueue.main.async { self.load() }
        }
    }

    func load() {
        guard phase == .idle || phase.isFailure else { return }
        availableModels = ModelDiscovery.availableFamilies()
        let family = selectedModel
        guard let dir = ModelDiscovery.directory(for: family) else {
            phase = .failed(family.missingModelHint)
            status = "limit \(EngineMemory.formatGiB(EngineMemory.availableBytes())) available"
            return
        }

        let effectiveCache = EngineMemory.effectiveCacheMB(for: family, requestedMB: cacheMB)
        cacheMB = effectiveCache
        phase = .loading
        status = "loading \(family.shortName) · \(DeviceProfile.current.summary) · cache \(EngineMemory.formatMB(effectiveCache)) · ctx \(Self.contextTokens) · limit \(EngineMemory.formatGiB(EngineMemory.availableBytes()))"
        print("TF before load [\(family.rawValue)]: \(status), footprint \(EngineMemory.formatGiB(EngineMemory.footprint().now)), thermal \(ProcessInfo.processInfo.thermalState.rawValue)")

        let config = EngineConfig(modelDir: dir, contextTokens: Self.contextTokens, cacheMB: effectiveCache)
        let newEngine = EngineFactory.make(family)

        queue.async {
            do {
                let stats = try newEngine.load(config: config)
                self.primeLater(newEngine)
                DispatchQueue.main.async {
                    self.engine = newEngine
                    self.phase = .ready
                    self.status = String(
                        format: "loaded %@ in %.1f s · cache %@ · peak %@",
                        dir.lastPathComponent,
                        stats.loadSeconds,
                        EngineMemory.formatMB(effectiveCache),
                        EngineMemory.formatGiB(stats.peakFootprintBytes)
                    )
                    print("TF " + self.status)
                    if let q = self.autochatPrompt() { self.send(q) }
                }
            } catch {
                let fp = EngineMemory.footprint()
                let msg = error.localizedDescription
                print("TF load failed [\(family.rawValue)]: \(msg), peak \(EngineMemory.formatGiB(fp.peak)), now \(EngineMemory.formatGiB(fp.now)), available \(EngineMemory.formatGiB(EngineMemory.availableBytes())), cache \(effectiveCache) MB")
                DispatchQueue.main.async {
                    self.phase = .failed(msg)
                }
            }
        }
    }

    /// Queues the system message's processing behind the load or reset that just ran: the app is ready at once, and a
    /// message sent meanwhile simply waits its turn on the same queue (no longer than it would have without this).
    private func primeLater(_ eng: TensorFoldEngine) {
        queue.async {
            let stats = eng.prime()
            guard stats.rc != 0 || stats.promptTokens > 0 else { return }
            EventLog.add("primed, rc \(stats.rc) \(stats.errorName), \(stats.promptTokens) tok" + String(format: " %.2f s", stats.prefillSeconds))
        }
    }

    func send(_ rawText: String) {
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard phase == .ready, !serverActive, !text.isEmpty, let eng = engine else { return }
        messages.append(ChatMessage(role: .user, text: text))
        messages.append(ChatMessage(role: .assistant, text: ""))
        let index = messages.count - 1
        phase = .generating
        turnStartedAt = Date()
        EventLog.add("turn start, prompt \(text.count) chars, message \(index)")
        if autochatPrompt() == nil || Self.voiceTest { onTurnStart?() }

        let flag = StopFlag()
        self.stopFlag = flag
        let temperature: Float = sampling ? 0.7 : 0
        let isAutochat = autochatPrompt() != nil

        queue.async {
            let stats = eng.generate(prompt: text, maxTokens: Self.replyTokens, temperature: temperature) { piece in
                DispatchQueue.main.async {
                    if index < self.messages.count {
                        if self.messages[index].text.isEmpty {
                            EventLog.add(String(format: "first token %.2f s after turn start", Date().timeIntervalSince(self.turnStartedAt)))
                        }
                        self.messages[index].text += piece
                    }
                    self.onAssistantPiece?(piece)
                }
                return flag.isStopped
            }
            // While the answer is still being read out: what the next turn starts with, whatever is said.
            if !isAutochat { self.primeLater(eng) }
            DispatchQueue.main.async {
                let stopped = flag.isStopped
                self.stopFlag = nil
                self.phase = .ready
                self.onAssistantDone?()
                EventLog.add("turn end, rc \(stats.rc) \(stats.errorName), prefill \(stats.promptTokens) tok" + String(format: " %.2f s, decode ", stats.prefillSeconds) + "\(stats.generatedTokens) tok" + String(format: " %.1f tok/s, stopped ", stats.decodeTokPerSec) + "\(stopped)")
                // A stopped answer says so: a turn that ends after a word or two must not look like a hang.
                if stopped, stats.rc == 0 { self.messages.append(ChatMessage(role: .note, text: "Stopped.")) }
                if stats.rc != 0 {
                    if index < self.messages.count, self.messages[index].text.isEmpty {
                        self.messages.remove(at: index)
                    }
                    let why = stats.errorName == "ContextFull"
                        ? "context full (\(Self.contextTokens) tokens): start a new chat"
                        : "error: \(stats.errorName)"
                    self.messages.append(ChatMessage(role: .note, text: why))
                }
                self.status = String(
                    format: "prefill %d tok %.1f tok/s · decode %d tok %.1f tok/s · ctx %d · peak %@",
                    stats.promptTokens, stats.prefillTokPerSec,
                    stats.generatedTokens, stats.decodeTokPerSec,
                    stats.contextTokens, EngineMemory.formatGiB(stats.peakFootprintBytes)
                ) + (stopped ? " · stopped" : "")
                if isAutochat {
                    print("TF reply: " + (index < self.messages.count ? self.messages[index].text : ""))
                    print("TF rc \(stats.rc) " + self.status + " · thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
                    print("TF after turn: footprint \(EngineMemory.formatGiB(stats.currentFootprintBytes)), available \(EngineMemory.formatGiB(EngineMemory.availableBytes()))")
                    self.engine = nil
                    let finish = {
                        self.queue.async {
                            eng.close()
                            fflush(stdout)
                            exit(0)
                        }
                    }
                    guard Self.voiceTest else { finish(); return }
                    // Voice test: let the answer be spoken to the end (at most 90 s) before the app exits.
                    Task { @MainActor in
                        for _ in 0..<180 {
                            try? await Task.sleep(for: .milliseconds(500))
                            if self.voiceBusy?() != true { break }
                        }
                        print("TF voice test end")
                        finish()
                    }
                }
            }
        }
    }

    /// Stops the running answer. Returns false when the tap was ignored: the Stop button takes the place of the
    /// send arrow the moment a turn starts, so the second tap of a double tap would otherwise cut the answer off
    /// at its first word.
    @discardableResult
    func stop() -> Bool {
        guard let flag = stopFlag else { return false }
        let age = Date().timeIntervalSince(turnStartedAt)
        guard age > 1.0 else {
            EventLog.add(String(format: "stop tap ignored %.2f s after turn start", age))
            return false
        }
        flag.isStopped = true
        EventLog.add(String(format: "stop tapped %.1f s after turn start", age))
        return true
    }

    func newChat() {
        guard phase == .ready, !serverActive, let eng = engine else { return }
        messages = []
        queue.async {
            do {
                try eng.reset()
                self.primeLater(eng)
            } catch {
                DispatchQueue.main.async { self.phase = .failed(error.localizedDescription) }
            }
        }
    }

    /// Hands the engine to the API server (`on`) or back to the app's chat. Either way the chat on screen is cleared
    /// and the engine forgets its conversation and reads the system message again; `then` runs on the engine's queue
    /// once that is done, ahead of any request, with true when the engine holds no conversation (also when no model is
    /// loaded yet: a model loads with none).
    func setServing(_ on: Bool, then: @escaping @Sendable (_ fresh: Bool) -> Void) {
        guard on != serverActive, phase != .generating else { return }
        serverActive = on
        messages = []
        let eng = engine
        EventLog.add("api server \(on ? "takes" : "hands back") the engine")
        queue.async {
            var fresh = true
            if let eng {
                do {
                    try eng.reset()
                    _ = eng.prime()
                } catch {
                    fresh = false
                    EventLog.add("api server: engine reset failed: \(error.localizedDescription)")
                }
            }
            then(fresh)
        }
    }

    /// Runs `work` on the engine's queue, after everything queued before it, with the engine loaded now (nil if none).
    func onEngineQueue(_ work: @escaping @Sendable (TensorFoldEngine?) -> Void) {
        let eng = engine
        queue.async { work(eng) }
    }

    /// The loaded model's folder name, the id the API server reports.
    var modelID: String {
        ModelDiscovery.directory(for: selectedModel)?.lastPathComponent ?? selectedModel.displayName
    }

    func greedyCheck() {
        guard phase == .ready || phase.isFailure || phase == .idle, !serverActive else { return }
        let family = selectedModel
        guard let dir = ModelDiscovery.directory(for: family) else { return }
        checking = true
        checkMatched = false
        checkLines = ["running \(family.displayName) greedy check..."]

        let old = engine
        engine = nil
        phase = .loading
        let effectiveCache = EngineMemory.effectiveCacheMB(for: family, requestedMB: cacheMB)
        let config = EngineConfig(modelDir: dir, contextTokens: Self.contextTokens, cacheMB: effectiveCache)

        queue.async {
            old?.close()
            let checker = EngineFactory.make(family)
            let result = checker.greedyCheck(config: config)
            print(result.lines.joined(separator: "\n"))
            DispatchQueue.main.async {
                self.checkLines = result.lines
                self.checkMatched = result.matched
                self.checking = false
                self.messages = []
                self.phase = .idle
                self.load()
            }
        }
    }
}
