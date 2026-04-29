import Foundation

public struct GigaAMResult: Sendable, Codable {
    public let text: String
    public let segments: [GigaAMSegment]
    public let duration: TimeInterval?

    public init(
        text: String,
        segments: [GigaAMSegment] = [],
        duration: TimeInterval? = nil
    ) {
        self.text = text
        self.segments = segments
        self.duration = duration
    }
}

public struct GigaAMSegment: Sendable, Codable {
    public let text: String
    public let start: TimeInterval?
    public let end: TimeInterval?

    public init(
        text: String,
        start: TimeInterval? = nil,
        end: TimeInterval? = nil
    ) {
        self.text = text
        self.start = start
        self.end = end
    }
}
