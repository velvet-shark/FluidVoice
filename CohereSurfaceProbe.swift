// Isolate the installed Cohere v2 2B Core ML decoder. No audio, app, or screen input.
// Run with gpu or cpu, followed by 120 or 240. An optional third argument is a decoder .mlmodelc path.
// The counter covers the entire Mac. Small fluctuations can come from unrelated apps.
import CoreML
import Foundation

enum ProbeError: Error {
    case usage, incompatibleModel, counterUnavailable, budgetExceeded
}

func surfaceCount() throws -> Int {
    let task = Process()
    let pipe = Pipe()
    task.executableURL = URL(fileURLWithPath: "/usr/sbin/ioclasscount")
    task.arguments = ["IOSurface"]
    task.standardOutput = pipe
    try task.run()
    task.waitUntilExit()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    guard task.terminationStatus == 0,
          let value = String(decoding: data, as: UTF8.self).split(separator: "=").last,
          let count = Int(value.trimmingCharacters(in: .whitespacesAndNewlines)) else {
        throw ProbeError.counterUnavailable
    }
    return count
}

func makeArrays(_ specs: [String: MLFeatureDescription]) throws -> [String: MLMultiArray] {
    try specs.mapValues { spec in
        guard let c = spec.multiArrayConstraint else { throw ProbeError.incompatibleModel }
        let array = try MLMultiArray(shape: c.shape, dataType: c.dataType)
        _ = array.withUnsafeMutableBytes { bytes, _ in
            bytes.initializeMemory(as: UInt8.self, repeating: 0)
        }
        return array
    }
}

func runDecoder(url: URL, units: MLComputeUnits, steps: Int, baseline: Int) throws {
    let config = MLModelConfiguration()
    config.computeUnits = units
    let model = try MLModel(contentsOf: url, configuration: config)
    let inputs = try makeArrays(model.modelDescription.inputDescriptionsByName)
    let outputs = try makeArrays(model.modelDescription.outputDescriptionsByName)
    guard let mask = inputs["cross_mask"], mask.count == 438,
          let token = inputs["token"], let position = inputs["position"],
          let keys = inputs["self_keys"], keys.shape.count == 4, keys.shape[2].intValue >= steps,
          let logits = outputs["logits"] else { throw ProbeError.incompatibleModel }
    // A fixed synthetic mask and zeroed attention caches isolate the call itself.
    // These are not real speech features and the output is not a transcript.
    for i in 0..<72 { mask[i] = 1 }
    let provider = try MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
    let options = MLPredictionOptions()
    options.outputBackings = outputs
    let start = Date()
    for i in 0..<steps {
        try autoreleasepool {
            token[0] = NSNumber(value: 4 + i % 200)
            position[0] = NSNumber(value: i)
            _ = try model.prediction(from: provider, options: options)
            _ = logits[0].floatValue
        }
        if i == 0 || (i + 1).isMultiple(of: 40) {
            let count = try surfaceCount()
            print("step", i + 1, "IOSurface", count)
            guard count < baseline + 2000, Date().timeIntervalSince(start) < 60 else {
                throw ProbeError.budgetExceeded
            }
        }
    }
    try withExtendedLifetime((model, options, provider)) {
        Thread.sleep(forTimeInterval: 0.6)
        print("model still loaded", try surfaceCount())
    }
}

func run() throws {
    let args = CommandLine.arguments
    guard (3...4).contains(args.count), ["cpu", "gpu"].contains(args[1]),
          let steps = Int(args[2]), [120, 240].contains(steps) else { throw ProbeError.usage }
    let path = "Library/Application Support/FluidAudio/Models/cohere-asr-v2-2b-coreml/CohereDecoderStep.mlmodelc"
    let url = args.count == 4 ? URL(fileURLWithPath: args[3]) :
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(path)
    let units: MLComputeUnits = args[1] == "cpu" ? .cpuOnly : .cpuAndGPU
    let baseline = try surfaceCount()
    guard baseline < 15000 else { throw ProbeError.budgetExceeded }
    print("mode", args[1] == "cpu" ? "cpuOnly" : "cpuAndGPU", "baseline", baseline)
    try autoreleasepool { try runDecoder(url: url, units: units, steps: steps, baseline: baseline) }
    Thread.sleep(forTimeInterval: 1.0)
    print("after releasing model and draining pool", try surfaceCount())
}

setbuf(stdout, nil)
do {
    try run()
} catch {
    print("Probe stopped", error)
    exit(1)
}
