import FluidAudio
import CoreML
import Foundation

let args = CommandLine.arguments
let directory = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/FluidAudio/Models/cohere-asr-v2-2b-coreml")
let manager = CohereV2AsrManager()
let manifest = try CohereV2Manifest.load(from: directory)
var units = try CohereV2ComputeUnits.defaults(for: manifest)
if args[1] == "cpu" { units.decoder = .cpuOnly }
if args[1] == "ane" { units.decoder = .cpuAndNeuralEngine }
let engine = CohereV2Engine.coreML(args[1] == "baseline" ? nil : units)
try await manager.loadModels(from: directory, engine: engine, timing: true)
for input in args.dropFirst(2) {
    let url = URL(fileURLWithPath: input)
    let audio = try AudioConverter().resampleAudioFile(url)
    print("Fixture", url.lastPathComponent, Double(audio.count)/16000, "seconds")
    for run in 0...5 {
        let start = Date()
        let result = try await manager.transcribe(audioSamples: audio, language: "auto")
        print("batch", run, Int(Date().timeIntervalSince(start)*1000), "ms", result.words.count, "words", result.text)
    }
    try await manager.startStream(language: "auto", partialIntervalSeconds: 0.9)
    for i in stride(from: 0, to: audio.count, by: 16000) {
        let start = Date()
        if let part = try await manager.appendStream(Array(audio[i..<min(i+16000, audio.count)])) {
            print("preview", i/16000, Int(Date().timeIntervalSince(start)*1000), "ms",part.text)
        }
    }
    let final = try await manager.finishStream()
    print("final",final.words.count,"words",final.text)
}
await manager.unload()
