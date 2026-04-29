import Foundation
@preconcurrency import MLX
@preconcurrency import MLXNN

public struct GigaAMProTranscription: Sendable {
    public let tokenIds: [Int]
    public let text: String
    public let encodedLength: Int
}

public struct GigaAMProTranscriptionTiming: Sendable {
    public let arraySec: TimeInterval
    public let encoderSec: TimeInterval
    public let rnntGreedySec: TimeInterval
    public let rnntDecoderSec: TimeInterval
    public let rnntJointSec: TimeInterval
    public let rnntReadbackSec: TimeInterval
    public let rnntStepCount: Int
    public let tokenizerSec: TimeInterval
    public let totalSec: TimeInterval
}

public struct GigaAMProTimedTranscription: Sendable {
    public let transcription: GigaAMProTranscription
    public let timing: GigaAMProTranscriptionTiming
}

public final class GigaAMProModel: @unchecked Sendable {
    public let bundle: ModelBundle
    private let melProcessor: MelSpectrogramProcessor

    private let store: GigaAMTensorStore
    private let encoder: GigaAMEncoder
    private let head: GigaAMRNNTHead
    private let greedyDecoder: RNNTGreedyDecoder
    private let tokenizer: SentencePieceTokenizer

    public init(bundle: ModelBundle) throws {
        self.bundle = bundle

        guard let assetsDirectory = bundle.directory ?? bundle.tokenizerURL?.deletingLastPathComponent() else {
            throw GigaAMError.modelDirectoryNotFound("Cannot resolve model assets directory")
        }

        self.melProcessor = try MelSpectrogramProcessor(
            config: MelSpectrogramConfig(sampleRate: bundle.manifest.sampleRate),
            assetsDirectory: assetsDirectory
        )

        guard let weightsURL = bundle.weightsURL else {
            throw GigaAMError.weightsNotFound("weights file is not attached")
        }

        guard let tokenizerURL = bundle.tokenizerURL else {
            throw GigaAMError.fileNotFound("tokenizer.model is not attached")
        }

        self.store = try GigaAMTensorStore(weightsURL: weightsURL)
        self.encoder = try GigaAMEncoder(store: store)
        self.head = try GigaAMRNNTHead(store: store, blankId: 1024)
        self.greedyDecoder = RNNTGreedyDecoder(
            config: RNNTGreedyDecoderConfig(
                blankId: 1024,
                maxSymbolsPerFrame: 10
            )
        )
        self.tokenizer = try SentencePieceTokenizer(modelURL: tokenizerURL)
    }

    public func transcribe(
        features: [Float],
        shape: [Int],
        length: Int
    ) throws -> GigaAMProTranscription {
        try transcribeTimed(
            features: features,
            shape: shape,
            length: length
        ).transcription
    }

    public func transcribeTimed(
        features: [Float],
        shape: [Int],
        length: Int
    ) throws -> GigaAMProTimedTranscription {
        guard shape.count == 3 else {
            throw GigaAMError.invalidArguments("Expected features shape [B, 64, T], got \(shape)")
        }

        guard shape[0] == 1 else {
            throw GigaAMError.invalidArguments("Only batch size 1 is supported now, got \(shape[0])")
        }

        guard shape[1] == 64 else {
            throw GigaAMError.invalidArguments("Expected 64 mel features, got \(shape[1])")
        }

        guard features.count == shape.reduce(1, *) else {
            throw GigaAMError.invalidArguments(
                "Feature count mismatch: got \(features.count), expected \(shape.reduce(1, *))"
            )
        }

        let totalStart = Self.now()

        let arrayStart = Self.now()
        let featureArray = MLXArray(features, shape)
        let arraySec = Self.now() - arrayStart

        let encoderStart = Self.now()
        let encoderOutput = encoder.forward(features: featureArray, length: length)
        let encoderSec = Self.now() - encoderStart

        let rnntStart = Self.now()
        let greedyTimed = try greedyDecoder.decodeTimed(
            head: head,
            encoded: encoderOutput.encoded,
            encodedLength: encoderOutput.length
        )
        let greedy = greedyTimed.result
        let rnntTiming = greedyTimed.timing
        let rnntGreedySec = Self.now() - rnntStart

        let tokenizerStart = Self.now()
        let text = try tokenizer.decode(tokenIds: greedy.tokens)
        let tokenizerSec = Self.now() - tokenizerStart

        let totalSec = Self.now() - totalStart

        return GigaAMProTimedTranscription(
            transcription: GigaAMProTranscription(
                tokenIds: greedy.tokens,
                text: text,
                encodedLength: encoderOutput.length
            ),
            timing: GigaAMProTranscriptionTiming(
                arraySec: arraySec,
                encoderSec: encoderSec,
                rnntGreedySec: rnntGreedySec,
                rnntDecoderSec: rnntTiming.decoderSec,
                rnntJointSec: rnntTiming.jointSec,
                rnntReadbackSec: rnntTiming.readbackSec,
                rnntStepCount: rnntTiming.stepCount,
                tokenizerSec: tokenizerSec,
                totalSec: totalSec
            )
        )
    }


    public func transcribe(
        samples: [Float],
        sampleRate: Int
    ) throws -> GigaAMProTranscription {
        guard sampleRate == bundle.manifest.sampleRate else {
            throw GigaAMError.invalidArguments(
                "Expected sampleRate \(bundle.manifest.sampleRate), got \(sampleRate)"
            )
        }

        let featureInput = try melProcessor.computeFlat(samples: samples)

        return try transcribe(
            features: featureInput.features,
            shape: featureInput.shape,
            length: featureInput.length
        )
    }

    private static func now() -> TimeInterval {
        Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000
    }

    public func transcribe(features: [[Float]]) throws -> [Int] {
        guard let first = features.first else {
            throw GigaAMError.invalidArguments("Empty features")
        }

        let flat = features.flatMap { $0 }
        let result = try transcribe(
            features: flat,
            shape: [1, features.count, first.count],
            length: first.count
        )

        return result.tokenIds
    }
}
