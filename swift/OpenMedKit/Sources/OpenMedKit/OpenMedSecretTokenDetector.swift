import Foundation

/// Credential categories, with the raw values of `openmed.core.secrets`.
public enum OpenMedSecretTokenCategory: String, Codable, Equatable, Sendable, CaseIterable {
    /// A provider access token, such as a GitHub, Slack or Hugging Face token, or a JWT.
    case accessToken = "access_token"
    /// A provider API key, such as an `sk-` or `AIza` key.
    case apiKey = "api_key"
    /// An AWS access key identifier.
    case accessKey = "access_key"
    /// A PEM or PGP private-key block.
    case privateKey = "private_key"
}

/// The category and position of a credential, never the matched text.
public struct OpenMedSecretTokenFinding: Codable, Equatable, Sendable {
    public let category: OpenMedSecretTokenCategory

    /// Inclusive Unicode scalar (code point) offset in the original text.
    public let start: Int

    /// Exclusive Unicode scalar (code point) offset in the original text.
    public let end: Int

    public init(category: OpenMedSecretTokenCategory, start: Int, end: Int) {
        self.category = category
        self.start = start
        self.end = end
    }
}

extension OpenMedSecretTokenFinding: CustomStringConvertible {
    public var description: String {
        "[\(category.rawValue)] (\(start):\(end))"
    }
}

/// Finds provider tokens and private-key blocks in text, on device.
///
/// This ports `_TOKEN_PATTERNS` and `_private_key_candidates` from
/// `openmed/core/secrets.py`. Header and `NAME=value` detection, fingerprints
/// and redaction are not part of the port. The detector recognizes shapes
/// only and never logs or keeps the text.
public enum OpenMedSecretTokenDetector {
    /// Return the credentials in `text`, ordered by position.
    ///
    /// Findings never overlap. Where two shapes compete for the same text, the
    /// higher priority wins, then the earlier start. A private-key `BEGIN` line
    /// with no matching `END` line covers the rest of the text.
    public static func detect(in text: String) -> [OpenMedSecretTokenFinding] {
        let candidates = tokenCandidates(in: text) + privateKeyCandidates(in: text)
        return findings(from: select(candidates), in: text)
    }

    private struct TokenPattern: Sendable {
        let regex: NSRegularExpression
        let category: OpenMedSecretTokenCategory
        let priority: Int

        /// Wrap `shape` in the token boundaries every Python pattern uses.
        init(_ shape: String, _ category: OpenMedSecretTokenCategory, priority: Int) {
            regex = OpenMedSecretTokenDetector.compile("(?<![A-Za-z0-9_])\(shape)(?![A-Za-z0-9_])")
            self.category = category
            self.priority = priority
        }
    }

    private static let tokenPatterns: [TokenPattern] = [
        .init("github_pat_[A-Za-z0-9_]{20,255}", .accessToken, priority: 80),
        .init("gh[pousr]_[A-Za-z0-9]{20,255}", .accessToken, priority: 80),
        .init("xox[baprs]-[A-Za-z0-9-]{10,255}", .accessToken, priority: 80),
        .init("xapp-[A-Za-z0-9-]{10,255}", .accessToken, priority: 80),
        .init("hf_[A-Za-z0-9]{20,255}", .accessToken, priority: 80),
        .init(#"ya29\.[A-Za-z0-9_-]{20,255}"#, .accessToken, priority: 80),
        // The optional group consumes an incomplete JWT, so a long run is scanned only once.
        .init(#"eyJ[A-Za-z0-9_-]{8,}(\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})?"#, .accessToken, priority: 82),
        .init("AKIA[0-9A-Z]{16}", .accessKey, priority: 84),
        .init("ASIA[0-9A-Z]{16}", .accessKey, priority: 84),
        .init("AIza[0-9A-Za-z_-]{30,40}", .apiKey, priority: 82),
        .init("(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,255}", .apiKey, priority: 82),
        .init("sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,255}", .apiKey, priority: 82),
        .init("npm_[A-Za-z0-9]{20,255}", .apiKey, priority: 80),
        .init("pypi-[A-Za-z0-9_-]{20,255}", .apiKey, priority: 80),
    ]

    /// Python drops longer token matches. Only a JWT has no limit of its own.
    private static let maximumTokenLength = 4096

    private static let privateKeyBoundary = compile(
        "-----(BEGIN|END) ((?:(?:RSA|EC|DSA|OPENSSH|ENCRYPTED) )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
    )

    private static func compile(_ pattern: String) -> NSRegularExpression {
        do {
            return try NSRegularExpression(pattern: pattern)
        } catch {
            fatalError("Invalid secret token pattern: \(pattern)")
        }
    }

    /// A match before overlap resolution, in UTF-16 offsets.
    private struct Candidate {
        let start: Int
        let end: Int
        let category: OpenMedSecretTokenCategory
        let priority: Int
    }

    private static func tokenCandidates(in text: String) -> [Candidate] {
        let fullRange = NSRange(text.startIndex..., in: text)
        return tokenPatterns.flatMap { pattern in
            pattern.regex.matches(in: text, range: fullRange)
                .filter { $0.numberOfRanges == 1 || $0.range(at: 1).location != NSNotFound }
                .map(\.range)
                .filter { $0.length <= maximumTokenLength }
                .map {
                    Candidate(
                        start: $0.location,
                        end: $0.location + $0.length,
                        category: pattern.category,
                        priority: pattern.priority
                    )
                }
        }
    }

    /// Pair each `END` line with the first open `BEGIN` line of the same kind.
    /// A `BEGIN` line that is never closed covers the rest of the text.
    private static func privateKeyCandidates(in text: String) -> [Candidate] {
        let fullRange = NSRange(text.startIndex..., in: text)
        let source = text as NSString
        var candidates: [Candidate] = []
        var openStarts: [String: Int] = [:]

        for match in privateKeyBoundary.matches(in: text, range: fullRange) {
            let kind = source.substring(with: match.range(at: 2))
            if source.substring(with: match.range(at: 1)) == "BEGIN" {
                openStarts[kind] = openStarts[kind] ?? match.range.location
            } else if let start = openStarts.removeValue(forKey: kind) {
                let end = match.range.location + match.range.length
                candidates.append(Candidate(start: start, end: end, category: .privateKey, priority: 100))
            }
        }
        for start in openStarts.values {
            candidates.append(Candidate(start: start, end: fullRange.length, category: .privateKey, priority: 99))
        }
        return candidates
    }

    private static func select(_ candidates: [Candidate]) -> [Candidate] {
        let ranked = candidates.sorted {
            (-$0.priority, $0.start, -$0.end, $0.category.rawValue)
                < (-$1.priority, $1.start, -$1.end, $1.category.rawValue)
        }
        var selected: [Candidate] = []
        for candidate in ranked {
            // `selected` stays sorted, so only the two neighbors can overlap.
            var low = 0
            var high = selected.count
            while low < high {
                let middle = (low + high) / 2
                if selected[middle].start < candidate.start {
                    low = middle + 1
                } else {
                    high = middle
                }
            }
            let overlapsPrevious = low > 0 && selected[low - 1].end > candidate.start
            let overlapsNext = low < selected.count && selected[low].start < candidate.end
            if !overlapsPrevious && !overlapsNext {
                selected.insert(candidate, at: low)
            }
        }
        return selected
    }

    /// Convert ordered UTF-16 spans to scalar offsets.
    private static func findings(from selected: [Candidate], in text: String) -> [OpenMedSecretTokenFinding] {
        var index = text.startIndex
        var utf16Offset = 0
        var scalarOffset = 0

        func advance(to target: Int) -> Int {
            while utf16Offset < target {
                utf16Offset += UTF16.width(text.unicodeScalars[index])
                scalarOffset += 1
                text.unicodeScalars.formIndex(after: &index)
            }
            return scalarOffset
        }

        return selected.map { candidate in
            let start = advance(to: candidate.start)
            let end = advance(to: candidate.end)
            return OpenMedSecretTokenFinding(category: candidate.category, start: start, end: end)
        }
    }
}
