import Darwin
import Foundation

/// What this iPhone has to work with, read once at launch. Its RAM class sets the expert cache the app starts with,
/// the cache sizes it offers and how long a conversation may get.
///
/// Only the 8 GB class has been measured (iPhone 16 Pro Max, 8 Dec 2026), and it keeps exactly those settings. The
/// 12 GB class (iPhone 17 Pro, 17 Pro Max and iPhone Air) gets a larger cache and context. These sizes come from the
/// memory arithmetic, not from a run on such a phone: measure before quoting numbers for them.
///
/// Launch environment `TF_MEMORY_CLASS=8` (or `12`) forces a class, so the two can be compared on one 12 GB phone.
public struct DeviceProfile: Sendable {
    public enum MemoryClass: String, Sendable {
        case gb8 = "8 GB"
        case gb12 = "12 GB"

        /// iOS reports a little under the RAM on the box (an 8 GB phone shows about 7.5 GiB), so the line sits
        /// between the two classes rather than on either.
        static func from(physicalBytes: UInt64) -> MemoryClass {
            physicalBytes >= 10 * 1_073_741_824 ? .gb12 : .gb8
        }
    }

    /// The hardware identifier, for example `iPhone18,1`.
    public let machine: String
    public let physicalBytes: UInt64
    public let memoryClass: MemoryClass
    /// True when `TF_MEMORY_CLASS` chose the class instead of the RAM.
    public let forced: Bool

    public static let current = DeviceProfile(
        machine: machineIdentifier(),
        physicalBytes: ProcessInfo.processInfo.physicalMemory,
        override: ProcessInfo.processInfo.environment["TF_MEMORY_CLASS"]
    )

    init(machine: String, physicalBytes: UInt64, override: String?) {
        self.machine = machine
        self.physicalBytes = physicalBytes
        switch override {
        case "8": memoryClass = .gb8; forced = true
        case "12": memoryClass = .gb12; forced = true
        default: memoryClass = MemoryClass.from(physicalBytes: physicalBytes); forced = false
        }
    }

    /// Tokens one conversation may hold. 4096 is the measured setting; the 12 GB class doubles it.
    public var contextTokens: Int {
        switch memoryClass {
        case .gb8: return 4096
        case .gb12: return 8192
        }
    }

    /// A readable name for logs and the status line, for example "iPhone 17 Pro (12 GB)".
    public var summary: String {
        let name = Self.knownNames[machine] ?? machine
        return "\(name) (\(memoryClass.rawValue)\(forced ? ", forced" : ""))"
    }

    private static let knownNames: [String: String] = [
        "iPhone16,1": "iPhone 15 Pro", "iPhone16,2": "iPhone 15 Pro Max",
        "iPhone17,1": "iPhone 16 Pro", "iPhone17,2": "iPhone 16 Pro Max",
        "iPhone17,3": "iPhone 16", "iPhone17,4": "iPhone 16 Plus", "iPhone17,5": "iPhone 16e",
        "iPhone18,1": "iPhone 17 Pro", "iPhone18,2": "iPhone 17 Pro Max",
        "iPhone18,3": "iPhone 17", "iPhone18,4": "iPhone Air",
    ]

    private static func machineIdentifier() -> String {
        var info = utsname()
        uname(&info)
        let id = withUnsafeBytes(of: info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        // The simulator reports the Mac's architecture; the device it stands for is in its environment.
        return ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? id
    }
}
