import Darwin
import Foundation

/// Supported on-device TensorFold MoE models.
public enum ModelFamily: String, CaseIterable, Identifiable, Sendable {
    case qwen4

    public var id: String { rawValue }

    /// The models this build shows and offers for download.
    public static let offered: [ModelFamily] = Array(allCases)

    public var displayName: String {
        switch self {
        case .qwen4: return "Qwen4-35B-A3B"
        }
    }

    public var shortName: String {
        switch self {
        case .qwen4: return "Qwen4"
        }
    }

    public var specSubtitle: String {
        switch self {
        case .qwen4: return "35B MoE · Q8 + NVFP4"
        }
    }

    public var cacheDefaultsKey: String {
        switch (self, DeviceProfile.current.memoryClass) {
        // ".v2": the measured defaults changed on 8 Dec 2026; a size stored under the old key is not carried over.
        case (.qwen4, .gb8): return "tf.qwen4.expertCacheMB.v2"
        // Its own key, so a size picked on an 8 GB phone does not follow a backup onto a 12 GB one.
        case (.qwen4, .gb12): return "tf.qwen4.expertCacheMB.v2.12gb"
        }
    }

    public var defaultCacheMB: Int {
        switch (self, DeviceProfile.current.memoryClass) {
        // Sizes of the fastest measured runs on the iPhone 16 Pro Max (8 Dec 2026).
        case (.qwen4, .gb8): return 1536
        // Not measured yet: twice the 8 GB size, about 6 GB peak with the engine, half of a 12 GB phone's RAM.
        case (.qwen4, .gb12): return 3072
        }
    }

    public var cacheChoicesMB: [Int] {
        switch (self, DeviceProfile.current.memoryClass) {
        case (.qwen4, .gb8): return [256, 512, 1024, 1536, 2048, 2560, 3072]
        case (.qwen4, .gb12): return [512, 1024, 1536, 2048, 3072, 4096, 5120, 6144]
        }
    }

    /// Estimated non-cache engine RAM footprint (MB) at `contextTokens`, used to cap cache safely below jetsam.
    /// 2900 MB is the 4K-context figure; each further 1K tokens is counted at 128 MB, more than this model's
    /// attention keeps per token (most of its layers are linear attention), so a longer context errs on the safe side.
    public func engineNeedMB(contextTokens: Int) -> Int {
        switch self {
        case .qwen4: return 2900 + max(0, contextTokens - 4096) / 1024 * 128
        }
    }

    public var greedyPromptTokens: [UInt32] { [9419] }
    public var greedyNewTokens: Int { 32 }

    public var greedyReferenceIds: [UInt32] {
        switch self {
        case .qwen4:
            return [11, 353, 2688, 4313, 310, 1236, 264, 4145, 1746, 1332, 488, 599, 310, 4066, 383, 264,
                    3037, 310, 1236, 264, 3542, 7538, 13, 353, 599, 279, 1970, 364, 279, 3542, 28055, 11]
        }
    }

    public var missingModelHint: String {
        switch self {
        case .qwen4:
            return "No Qwen4 model found. Copy the Qwen4-35B-A3B-NVFP4 folder (with config.json) into the app's Documents."
        }
    }
}

/// Engine-level configuration passed on load (never ignored by the UI layer).
public struct EngineConfig: Sendable {
    public let modelDir: URL
    public let contextTokens: Int
    public let cacheMB: Int
    public let forecastExperts: Int

    public init(modelDir: URL, contextTokens: Int = 4096, cacheMB: Int, forecastExperts: Int = 2) {
        self.modelDir = modelDir
        self.contextTokens = contextTokens
        self.cacheMB = cacheMB
        self.forecastExperts = forecastExperts
    }
}

/// Unified telemetry returned by load and generate calls across all TensorFold backends.
public struct TurnStats: Sendable {
    public var rc: Int32 = 0
    public var loadSeconds: Double = 0
    public var prefillSeconds: Double = 0
    public var decodeSeconds: Double = 0
    public var prefillTokPerSec: Double = 0
    public var decodeTokPerSec: Double = 0
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var contextTokens: Int = 0
    public var peakFootprintBytes: UInt64 = 0
    public var currentFootprintBytes: UInt64 = 0
    public var errorName: String = ""
}

public struct GreedyCheckResult: Sendable {
    public let lines: [String]
    public let matched: Bool
}

public enum EngineError: Error, LocalizedError {
    case loadFailed(String)
    case resetFailed(String)
    case notLoaded

    public var errorDescription: String? {
        switch self {
        case .loadFailed(let msg): return "load failed: \(msg)"
        case .resetFailed(let msg): return "reset failed: \(msg)"
        case .notLoaded: return "engine not loaded"
        }
    }
}

/// Shared minimal interface matching the cross-platform TensorFold mobile contract:
/// load, set cache MB (via EngineConfig), generate with token callback, reset, close, and telemetry.
public protocol TensorFoldEngine: AnyObject, Sendable {
    var family: ModelFamily { get }
    var isLoaded: Bool { get }
    func load(config: EngineConfig) throws -> TurnStats
    func generate(prompt: String, maxTokens: Int, temperature: Float, onToken: @escaping (String) -> Bool) -> TurnStats
    func reset() throws
    func close()
    func greedyCheck(config: EngineConfig) -> GreedyCheckResult
    /// Processes the part every conversation starts with (the system message) ahead of the first turn, so that
    /// turn only has the user's words left to process. Call it on the engine's queue after `load` and `reset`.
    func prime() -> TurnStats
}

public extension TensorFoldEngine {
    func prime() -> TurnStats { TurnStats(rc: 0) }
}

public enum EngineMemory {
    public static func footprint() -> (now: UInt64, peak: UInt64) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        let peak = info.ledger_phys_footprint_peak > 0 ? UInt64(info.ledger_phys_footprint_peak) : info.phys_footprint
        return (info.phys_footprint, peak)
    }

    public static func availableBytes() -> UInt64 {
        UInt64(os_proc_available_memory())
    }

    public static func formatGiB(_ bytes: UInt64) -> String {
        String(format: "%.2f GiB", Double(bytes) / 1073741824.0)
    }

    public static func formatMB(_ mb: Int) -> String {
        mb >= 1024 ? String(format: "%.1f GB", Double(mb) / 1024.0) : "\(mb) MB"
    }

    /// Computes effective cache size in MB: reads user preference (or env override), capped to fit process memory.
    public static func effectiveCacheMB(for family: ModelFamily, requestedMB: Int? = nil) -> Int {
        let stored = UserDefaults.standard.integer(forKey: family.cacheDefaultsKey)
        let want = requestedMB ?? (stored > 0 ? stored : family.defaultCacheMB)
        let availableMB = Int(availableBytes() / 1048576)
        guard availableMB > 0 else { return want }
        let need = family.engineNeedMB(contextTokens: DeviceProfile.current.contextTokens)
        let fits = max(128, (availableMB - need) / 64 * 64)
        return min(want, fits)
    }
}

/// Discovers model directories placed in the app's Documents folder by inspecting config.json and folder names.
public enum ModelDiscovery {
    public static func directory(for family: ModelFamily) -> URL? {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        var candidates: [URL] = []
        if FileManager.default.fileExists(atPath: docs.appendingPathComponent("config.json").path) {
            candidates.append(docs)
        }
        let kids = (try? FileManager.default.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
        // A folder ending in .partial is a model download that is not complete and verified yet: never a model.
        for kid in kids where !kid.lastPathComponent.hasSuffix(".partial")
            && FileManager.default.fileExists(atPath: kid.appendingPathComponent("config.json").path) {
            candidates.append(kid)
        }
        // Prefer an exact family match via config.json model_type / architectures or folder name.
        if let exact = candidates.first(where: { matches(url: $0, family: family) }) {
            return exact
        }
        // If only one model folder exists and no other family claims it, only return it if it matches.
        return nil
    }

    public static func availableFamilies() -> [ModelFamily] {
        ModelFamily.offered.filter { directory(for: $0) != nil }
    }

    private static func matches(url: URL, family: ModelFamily) -> Bool {
        let name = url.lastPathComponent.lowercased()
        let configURL = url.appendingPathComponent("config.json")
        var modelType = ""
        if let data = try? Data(contentsOf: configURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            modelType = (obj["model_type"] as? String ?? "").lowercased()
            if let archs = obj["architectures"] as? [String] {
                modelType += " " + archs.joined(separator: " ").lowercased()
            }
        }
        switch family {
        case .qwen4:
            return modelType.contains("qwen") || name.contains("qwen")
        }
    }
}

/// Internal C callback trampoline for token streaming.
final class StreamCallbackBox {
    let onToken: (String) -> Bool
    init(onToken: @escaping (String) -> Bool) { self.onToken = onToken }
}

private func cErrorString<T>(_ tuple: T) -> String {
    withUnsafeBytes(of: tuple) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}

// MARK: - Qwen4 Backend (libtfqwen4.a)

public final class Qwen4Engine: TensorFoldEngine, @unchecked Sendable {
    public let family: ModelFamily = .qwen4
    private var session: OpaquePointer?

    public var isLoaded: Bool { session != nil }

    public init() {}

    deinit { close() }

    private static let systemMessage = "You are running entirely on this iPhone through the TensorFold engine. "
        + "You work offline and need no internet connection. The app reads your answers aloud when the user asks by voice."
    private static let measuredProfile: [(String, String)] = [
        ("TF_QWEN4_GPU_WARM", "1"),
        ("TF_QWEN4_GPU_WARM_GAP_US", "1000"),
        ("TF_QWEN4_EXPERT_SPLIT", "1"),
        ("TF_QWEN4_EXPERT_FORECAST_SRC", "1"),
        ("TF_QWEN4_TG32", "3"),
        ("TF_QWEN4_MOE_SERIAL", "3"),
        ("TF_QWEN4_MOE_SERIAL_T", "1"),
    ]

    private func applyProfile(config: EngineConfig) {
        setenv("TF_QWEN4_ROUTED", "1", 0)
        setenv("TF_QWEN4_RESIDENT_Q8", "1", 0)
        // The fastest configuration measured on the iPhone 16 Pro Max (8 Dec 2026: 5.9 tok/s at 1536 MB, the same
        // reply as the reference in every run). The engine's own defaults are unchanged, so the app asks for it.
        // A value in the launch environment wins, so a headless test run can still vary each switch.
        for (key, value) in Self.measuredProfile { setenv(key, value, 0) }
        // Without it the model guesses it is a cloud service and tells the user it needs the internet.
        // Headless benchmark turns stay without it, so their replies remain comparable with the engine's references.
        let env = ProcessInfo.processInfo.environment
        if env["TF_QWEN4_AUTOCHAT"] == nil, env["TF_AUTOCHAT"] == nil { setenv("TF_QWEN4_SYSTEM", Self.systemMessage, 0) }
        setenv("TF_QWEN4_EXPERT_FORECAST", String(config.forecastExperts), 0)
        setenv("TF_QWEN4_EXPERT_CACHE_MB", String(config.cacheMB), 1)
    }

    public func load(config: EngineConfig) throws -> TurnStats {
        close()
        applyProfile(config: config)
        var raw = TFQwen4Stats()
        let s = config.modelDir.path.withCString { tf_qwen4_open($0, config.contextTokens, &raw) }
        let fp = EngineMemory.footprint()
        let err = cErrorString(raw.error_name)
        guard let s else {
            throw EngineError.loadFailed(err.isEmpty ? "unknown" : err)
        }
        self.session = s
        return TurnStats(
            rc: 0,
            loadSeconds: raw.load_seconds,
            peakFootprintBytes: fp.peak,
            currentFootprintBytes: fp.now
        )
    }

    public func generate(prompt: String, maxTokens: Int, temperature: Float, onToken: @escaping (String) -> Bool) -> TurnStats {
        guard let s = session else {
            return TurnStats(rc: -1, errorName: "NotLoaded")
        }
        let box = StreamCallbackBox(onToken: onToken)
        let user = Unmanaged.passRetained(box).toOpaque()
        var raw = TFQwen4Stats()
        let piece: TFQwen4Piece = { user, bytes, len in
            let b = Unmanaged<StreamCallbackBox>.fromOpaque(user!).takeUnretainedValue()
            var shouldStop = false
            if let bytes, len > 0 {
                let data = UnsafeRawBufferPointer(start: bytes, count: len)
                shouldStop = b.onToken(String(decoding: data, as: UTF8.self))
            }
            return shouldStop ? 1 : 0
        }
        let rc = prompt.withCString {
            tf_qwen4_chat(s, $0, strlen($0), maxTokens, temperature, piece, user, &raw)
        }
        Unmanaged<StreamCallbackBox>.fromOpaque(user).release()
        let fp = EngineMemory.footprint()
        return TurnStats(
            rc: rc,
            loadSeconds: raw.load_seconds,
            prefillSeconds: raw.prefill_seconds,
            decodeSeconds: raw.decode_seconds,
            prefillTokPerSec: raw.prefill_tokens_per_second,
            decodeTokPerSec: raw.decode_tokens_per_second,
            promptTokens: Int(raw.prompt_tokens),
            generatedTokens: Int(raw.generated),
            contextTokens: Int(raw.context_tokens),
            peakFootprintBytes: fp.peak,
            currentFootprintBytes: fp.now,
            errorName: cErrorString(raw.error_name)
        )
    }

    public func reset() throws {
        guard let s = session else { throw EngineError.notLoaded }
        if tf_qwen4_reset(s) != 0 { throw EngineError.resetFailed("tf_qwen4_reset") }
    }

    public func prime() -> TurnStats {
        guard let s = session else { return TurnStats(rc: -1, errorName: "NotLoaded") }
        var raw = TFQwen4Stats()
        let rc = tf_qwen4_prime(s, &raw)
        return TurnStats(
            rc: rc,
            prefillSeconds: raw.prefill_seconds,
            prefillTokPerSec: raw.prefill_tokens_per_second,
            promptTokens: Int(raw.prompt_tokens),
            contextTokens: Int(raw.context_tokens),
            errorName: cErrorString(raw.error_name)
        )
    }

    public func close() {
        if let s = session {
            session = nil
            tf_qwen4_close(s)
        }
    }

    public func greedyCheck(config: EngineConfig) -> GreedyCheckResult {
        close()
        applyProfile(config: config)
        var raw = TFQwen4Stats()
        let prompt = family.greedyPromptTokens
        let count = family.greedyNewTokens
        var out = [UInt32](repeating: 0, count: count)
        let rc = config.modelDir.path.withCString { p in
            tf_qwen4_greedy(p, prompt, prompt.count, &out, count, config.contextTokens, &raw)
        }
        let fp = EngineMemory.footprint()
        var lines: [String] = [
            "model: \(config.modelDir.lastPathComponent)",
            "device: \(DeviceProfile.current.summary)",
            "cache: \(EngineMemory.formatMB(config.cacheMB))",
            "limit: \(EngineMemory.formatGiB(EngineMemory.availableBytes())) available"
        ]
        if rc != 0 { lines.append("error: \(cErrorString(raw.error_name))") }
        lines.append(String(format: "load %.1f s, prefill %.2f s", raw.load_seconds, raw.prefill_seconds))
        lines.append(String(format: "decode %.2f tok/s (%u tokens)", raw.decode_tokens_per_second, raw.generated))
        lines.append("peak footprint \(EngineMemory.formatGiB(fp.peak)), now \(EngineMemory.formatGiB(fp.now))")
        let ids = Array(out.prefix(Int(raw.generated)))
        let matched = (rc == 0 && ids == family.greedyReferenceIds)
        lines.append(matched ? "ids MATCH the server reference" : "ids DIFFER from the server reference")
        lines.append("ids: " + ids.map(String.init).joined(separator: " "))
        return GreedyCheckResult(lines: lines, matched: matched)
    }
}

public enum EngineFactory {
    public static func make(_ family: ModelFamily) -> TensorFoldEngine {
        switch family {
        case .qwen4: return Qwen4Engine()
        }
    }
}
