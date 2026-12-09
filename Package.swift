// swift-tools-version:5.9
// The parts of the app that need no phone: the model download (manifest, resume arithmetic, sha256 check, the
// partial folder and the downloader itself), the voice sentence chunker, and the API server's HTTP, OpenAI and
// conversation logic. The app compiles the same files as part of its own target (project.yml takes everything under
// Sources), so `swift test` on a Mac exercises the code that ships.
//
// On Linux the model download is left out (it needs CryptoKit), so `swift test` there runs the voice and server tests.
import PackageDescription

var products: [Product] = [
    .library(name: "VoiceCore", targets: ["VoiceCore"]),
    .library(name: "ServerCore", targets: ["ServerCore"]),
]
var targets: [Target] = [
    .target(name: "VoiceCore", path: "Sources/Voice/Core"),
    .target(name: "ServerCore", path: "Sources/Server/Core"),
    .testTarget(name: "VoiceCoreTests", dependencies: ["VoiceCore"], path: "Tests/VoiceCoreTests"),
    .testTarget(name: "ServerCoreTests", dependencies: ["ServerCore"], path: "Tests/ServerCoreTests"),
]
#if !os(Linux)
products += [
    .library(name: "ModelDownloadCore", targets: ["ModelDownloadCore"]),
    .executable(name: "tfdl", targets: ["tfdl"]),
]
targets += [
    .target(name: "ModelDownloadCore", path: "Sources/Models/Core"),
    .executableTarget(name: "tfdl", dependencies: ["ModelDownloadCore"], path: "Tools/tfdl"),
    .testTarget(name: "ModelDownloadCoreTests", dependencies: ["ModelDownloadCore", "tfdl"], path: "Tests/ModelDownloadCoreTests"),
]
#endif

let package = Package(
    name: "ModelDownloadCore",
    platforms: [.macOS(.v13), .iOS(.v17)],
    products: products,
    targets: targets,
    swiftLanguageVersions: [.v5]
)
