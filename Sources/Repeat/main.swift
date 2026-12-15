import CoreML
import FluidAudio
import Foundation

enum ProbeError: Error { case counterFailed, highSurfaceCount, invalidMode }

func readCount() throws -> Int {
    let task = Process()
    let pipe = Pipe()
    task.executableURL = URL(fileURLWithPath: "/usr/sbin/ioclasscount")
    task.arguments = ["IOSurface"]
    task.standardOutput = pipe
    try task.run()
    task.waitUntilExit()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    guard task.terminationStatus == 0,
          let v = String(decoding: data, as: UTF8.self).split(separator: "=").last,
          let count = Int(v.trimmingCharacters(in: .whitespacesAndNewlines)) else {
        throw ProbeError.counterFailed
    }
    return count
}

let arguments = CommandLine.arguments
guard arguments.count == 3, ["cpu", "baseline"].contains(arguments[1]) else { throw ProbeError.invalidMode }
let initial = try readCount()
guard initial < 40000 else { throw ProbeError.highSurfaceCount }
let directory = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/FluidAudio/Models/cohere-asr-v2-2b-coreml")
let manager = CohereV2AsrManager()
var units = CohereV2ComputeUnits.gpu
units.decoder = .cpuOnly
let engine = CohereV2Engine.coreML(arguments[1] == "cpu" ? units : nil)
let samples = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: arguments[2]))
try await manager.loadModels(from: directory, engine: engine, timing: true)
let warm = try await manager.transcribe(audioSamples: samples, language: "auto")
print("Mode", arguments[1], "after warmup", try readCount(), "words", warm.words.count)
var matches = 0
var durations = [Int]()
for i in 1...20 {
    let start = Date()
    let result = try await manager.transcribe(audioSamples: samples, language: "auto")
    durations.append(Int(Date().timeIntervalSince(start) * 1000))
    if result.text == warm.text { matches += 1 }
    if i.isMultiple(of: 5) {
        let count = try readCount()
        print("transcriptions", i, "IOSurface", count)
        guard count < initial + 1800 else { throw ProbeError.highSurfaceCount }
    }
}
print("matches to warmup",matches,"of 20")
print("milliseconds",durations)
print("warmup text",warm.text)
await manager.unload()
try await Task.sleep(for: .seconds(1))
print("one second after unload", try readCount())
