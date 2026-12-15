// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "CohereRepro",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/altic-dev/FluidAudio.git", revision: "36b301ce3cb0052079e0d7c4f809713d4e7eb956")
    ],
    targets: ["Transcribe", "Repeat"].map { name in
        .executableTarget(
            name: name,
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            path: "Sources/" + name
        )
    }
)
