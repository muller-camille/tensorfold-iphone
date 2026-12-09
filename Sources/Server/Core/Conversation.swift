import Foundation

// The phone engine keeps one conversation: each call hands it the next user message, it renders the whole
// conversation with the chat template and reads only the tokens its stream has not seen yet. Its system message is
// fixed when the model loads, and there is no way to give it an assistant message it did not write itself.
//
// An OpenAI client sends the whole conversation with every request. The mirror remembers which conversation, as the
// client wrote it, the engine's stream stands for. A request that is that conversation plus one new user message is a
// continuation: only the new message goes to the engine and nothing is read twice. Anything else starts over: the
// engine forgets, and the request's conversation goes in as one user message (its system message first, earlier
// turns as a transcript).

/// What one request asks of the engine.
public struct TurnPlan: Equatable, Sendable {
    /// True: the engine forgets its conversation first.
    public let restart: Bool
    /// The user message to hand the engine.
    public let engineText: String
    /// The request's conversation after normalizing; the mirror holds it, plus the reply, after the turn.
    public let conversation: [APIMessage]
}

public struct ConversationMirror: Sendable {
    /// The conversation as the client wrote it (normalized) that the engine's stream currently stands for.
    public private(set) var messages: [APIMessage] = []

    public init() {}

    public mutating func clear() { messages = [] }

    public mutating func commit(_ plan: TurnPlan, reply: String) {
        messages = plan.conversation + [APIMessage(.assistant, reply)]
    }

    public func plan(for raw: [APIMessage], reuse: Bool = true) throws -> TurnPlan {
        let conversation = try Self.normalize(raw)
        if reuse, !messages.isEmpty, conversation.count == messages.count + 1,
           zip(messages, conversation).allSatisfy(Self.same) {
            return TurnPlan(restart: false, engineText: conversation[conversation.count - 1].content, conversation: conversation)
        }
        return TurnPlan(restart: true, engineText: Self.flatten(conversation), conversation: conversation)
    }

    /// Clients store replies as they received them, sometimes trimmed: compare without the surrounding whitespace.
    static func same(_ a: APIMessage, _ b: APIMessage) -> Bool {
        a.role == b.role && a.content.trimmingCharacters(in: .whitespacesAndNewlines) == b.content.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// One leading system message at most (several are joined), a system message later on goes in front of the next
    /// user message, and consecutive messages of one role are joined. The last message must be the user's.
    static func normalize(_ raw: [APIMessage]) throws -> [APIMessage] {
        var out: [APIMessage] = []
        var leadingSystem: [String] = []
        var heldSystem: [String] = []
        for m in raw {
            switch m.role {
            case .system:
                if out.isEmpty { leadingSystem.append(m.content) } else { heldSystem.append(m.content) }
            case .user:
                let text = (heldSystem + [m.content]).joined(separator: "\n\n")
                heldSystem = []
                if let last = out.last, last.role == .user {
                    out[out.count - 1].content += "\n\n" + text
                } else {
                    out.append(APIMessage(.user, text))
                }
            case .assistant:
                if !heldSystem.isEmpty {
                    out.append(APIMessage(.user, heldSystem.joined(separator: "\n\n")))
                    heldSystem = []
                }
                if let last = out.last, last.role == .assistant {
                    out[out.count - 1].content += "\n\n" + m.content
                } else {
                    out.append(APIMessage(.assistant, m.content))
                }
            }
        }
        guard heldSystem.isEmpty, let last = out.last, last.role == .user else {
            throw APIError.badRequest("the last message must be from the user")
        }
        guard !last.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw APIError.badRequest("the last user message is empty")
        }
        let system = leadingSystem.joined(separator: "\n\n")
        return system.isEmpty ? out : [APIMessage(.system, system)] + out
    }

    /// A whole conversation as one user message, for an engine that has just forgotten its own.
    static func flatten(_ conversation: [APIMessage]) -> String {
        var rest = conversation[...]
        var parts: [String] = []
        if let first = rest.first, first.role == .system {
            parts.append(first.content)
            rest = rest.dropFirst()
        }
        let latest = rest.removeLast().content
        if !rest.isEmpty {
            let turns = rest.map { ($0.role == .user ? "User: " : "Assistant: ") + $0.content }
            parts.append("Earlier in this conversation:\n\n" + turns.joined(separator: "\n\n"))
            parts.append("Reply to this latest message from the user:\n\n" + latest)
        } else {
            parts.append(latest)
        }
        return parts.joined(separator: "\n\n")
    }
}

/// Holds back the end of the streamed text that could still turn into a stop sequence, and cuts the reply where one
/// appears. The stop sequence itself is never sent.
public struct StopSequenceFilter: Sendable {
    private let stops: [[Unicode.Scalar]]
    private var held: [Unicode.Scalar] = []
    /// Everything passed on so far.
    public private(set) var emitted = ""
    public private(set) var hit = false

    public init(stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }.map { Array($0.unicodeScalars) }
    }

    /// The part of `piece` (with what was held before it) that can go to the client now.
    public mutating func feed(_ piece: String) -> String {
        guard !hit else { return "" }
        guard !stops.isEmpty else {
            emitted += piece
            return piece
        }
        held.append(contentsOf: piece.unicodeScalars)
        var cut: Int?
        for stop in stops {
            if let at = Self.firstIndex(of: stop, in: held) { cut = min(cut ?? at, at) }
        }
        if let cut {
            hit = true
            let out = Self.string(held[..<cut])
            held = []
            emitted += out
            return out
        }
        var keep = 0
        for stop in stops {
            var n = min(stop.count - 1, held.count)
            while n > keep {
                if held.suffix(n).elementsEqual(stop.prefix(n)) {
                    keep = n
                    break
                }
                n -= 1
            }
        }
        let out = Self.string(held.dropLast(keep))
        held = Array(held.suffix(keep))
        emitted += out
        return out
    }

    /// What is still held back, once the reply has ended without a stop sequence.
    public mutating func finish() -> String {
        guard !hit else { return "" }
        let out = Self.string(held[...])
        held = []
        emitted += out
        return out
    }

    private static func firstIndex(of needle: [Unicode.Scalar], in hay: [Unicode.Scalar]) -> Int? {
        guard needle.count <= hay.count else { return nil }
        for i in 0...(hay.count - needle.count) where hay[i] == needle[0] {
            if hay[i..<(i + needle.count)].elementsEqual(needle) { return i }
        }
        return nil
    }

    private static func string(_ scalars: ArraySlice<Unicode.Scalar>) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }
}
