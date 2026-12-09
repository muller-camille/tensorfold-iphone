import AVFoundation
import Speech
import SwiftUI
import UIKit

/// On-device voice chat: tap to talk, transcript is sent as the prompt, and the streamed
/// answer is spoken sentence by sentence while it is still being generated.
///
/// A spoken question starts a hands-free conversation: once its answer has been read out, the microphone opens
/// again by itself, until nothing is said for `noSpeechSeconds` or the mic button is tapped with nothing said.
///
/// Audio session policy: `.playAndRecord` is activated only while listening or speaking and
/// deactivated when idle. The microphone is released before the prompt is sent, so it is
/// never open while the model generates.
@MainActor
final class VoiceChat: NSObject, ObservableObject {
    enum Mode { case idle, listening, speaking }

    @Published private(set) var mode: Mode = .idle
    /// Live transcript while listening (mirrored into the composer field).
    @Published private(set) var transcript = ""
    /// When on, every answer is read aloud, whether the question was spoken or typed.
    /// When off, answers are not read aloud (voice input still works).
    @Published var speakAnswers: Bool = UserDefaults.standard.object(forKey: VoiceChat.speakKey) as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(speakAnswers, forKey: Self.speakKey)
            if !speakAnswers { stopSpeaking() }
        }
    }

    private static let speakKey = "tf.voice.speakAnswers"
    private static let voiceKey = "tf.voice.identifier"

    /// Identifier of the voice picked in the menu; nil: the best installed voice is chosen automatically.
    @Published var voiceIdentifier: String? = UserDefaults.standard.string(forKey: VoiceChat.voiceKey) {
        didSet {
            UserDefaults.standard.set(voiceIdentifier, forKey: Self.voiceKey)
            spokenLanguage.chosen = voiceIdentifier.flatMap { AVSpeechSynthesisVoice(identifier: $0) }
        }
    }

    /// Voices offered in the menu: the phone's own language first, then English.
    var voiceChoices: [AVSpeechSynthesisVoice] {
        let own = SpokenLanguage.base(Locale.current.identifier)
        var list = Array(SpokenLanguage.choices(for: own).prefix(8))
        if own != "en" { list += SpokenLanguage.choices(for: "en").prefix(6) }
        return list
    }
    private static let silenceSeconds = 1.0      // pause after speech that ends the turn (1.6, then 1.3, on 8 Dec 2026)
    private static let noSpeechSeconds = 10.0    // give up if nothing was said

    private weak var chat: ChatSession?
    private let capture = SpeechCapture()
    private let synthesizer = AVSpeechSynthesizer()
    private var chunker = SentenceChunker()
    private var voice: AVSpeechSynthesisVoice?    // voice for the language the user spoke
    private let spokenLanguage = SpokenLanguage()

    private var starting = false
    private var listenID = 0                      // invalidates callbacks of earlier listens
    private var notedFallback: String?            // recognizer language already reported as a fallback
    private var notedSpeakFailure = false         // audio output failure already reported
    private var notedVolume = false               // zero volume already reported
    private var turnID = 0                        // counts answers, so a late check knows its turn is over
    private var queuedCount = 0                   // sentences handed to the synthesizer this turn
    private var startedCount = 0                  // sentences the synthesizer actually began this turn
    private var silenceTimer: Task<Void, Never>?
    private var voiceTurn = false                 // current answer belongs to a spoken prompt
    private var answerDone = true
    private var bargedIn = false                  // user stopped speech for this answer
    private var pending = Set<ObjectIdentifier>() // utterances queued or being spoken
    private var sentByVoice = false               // the prompt being sent right now was spoken
    private var handsFree = false                 // listen again when the current answer has been read out
    private var resumeScheduled = false           // a listen-again check is already waiting

    override init() {
        super.init()
        synthesizer.delegate = self
        spokenLanguage.chosen = voiceIdentifier.flatMap { AVSpeechSynthesisVoice(identifier: $0) }
        let center = NotificationCenter.default
        for name in [AVAudioSession.interruptionNotification, UIApplication.willResignActiveNotification] {
            center.addObserver(self, selector: #selector(interrupted), name: name, object: nil)
        }
    }

    /// Connects to the chat session's streaming hooks. Call once (e.g. in `onAppear`).
    func attach(_ chat: ChatSession) {
        self.chat = chat
        chat.onAssistantPiece = { [weak self] piece in self?.answerPiece(piece) }
        chat.onAssistantDone = { [weak self] in self?.answerFinished() }
        chat.onTurnStart = { [weak self] in self?.turnStarted() }
        chat.voiceBusy = { [weak self] in
            guard let self else { return false }
            return !self.answerDone || !self.pending.isEmpty || self.synthesizer.isSpeaking
        }
    }

    /// A new answer is about to stream: drop what is left of the previous one and start clean.
    private func turnStarted() {
        if synthesizer.isSpeaking || !pending.isEmpty { stopSpeaking() }
        turnID += 1
        chunker.reset()
        bargedIn = false
        answerDone = false
        queuedCount = 0
        startedCount = 0
        voiceTurn = true
        handsFree = sentByVoice   // a typed question does not open the microphone afterwards
    }

    /// The single mic button action: stop speech (barge-in), finish listening, or start listening.
    func micTapped() {
        switch mode {
        case .speaking: EventLog.add("voice: speech stopped by tap"); stopSpeaking(); listenAgainIfHandsFree()
        case .listening: finishListening(send: true, why: "tap")
        case .idle: Task { await startListening() }
        }
    }

    // MARK: Listening

    private func startListening(auto: Bool = false) async {
        guard !starting, mode == .idle, chat?.phase == .ready else { return }
        starting = true
        defer { starting = false }

        guard let recognizer = SpeechCapture.onDeviceRecognizer() else {
            let language = Locale.current.localizedString(forIdentifier: Locale.current.identifier) ?? Locale.current.identifier
            note("Voice input is unavailable: on-device speech recognition is not installed for \(language). "
                 + "TensorFold never sends audio to a server. Add the language under Settings > General > Keyboard > Dictation.")
            return
        }
        if let problem = await SpeechCapture.requestPermissions() {
            note(problem)
            return
        }
        guard mode == .idle, chat?.phase == .ready else { return }
        guard recognizer.isAvailable else {
            note("Voice input is unavailable right now: the on-device speech recognizer is busy or disabled.")
            return
        }

        listenID += 1
        let id = listenID
        do {
            try activateSession()
            try capture.start(
                recognizer: recognizer,
                onUpdate: { [weak self] text, isFinal in
                    Task { @MainActor in self?.heard(text, isFinal: isFinal, id: id) }
                },
                onEnd: { [weak self] error in
                    Task { @MainActor in self?.recognitionEnded(error, id: id) }
                }
            )
        } catch {
            capture.stop()
            deactivateSessionIfIdle()
            note("Voice input failed to start: \(error.localizedDescription)")
            EventLog.add("voice: listening failed to start: \(error.localizedDescription)")
            return
        }
        EventLog.add("voice: listening\(auto ? " (auto)" : ""), recognizer \(recognizer.locale.identifier)")
        voice = SpokenLanguage.best(for: SpokenLanguage.base(recognizer.locale.identifier(.bcp47)))
        noteFallback(recognizer.locale)
        transcript = ""
        mode = .listening
        armTimer(Self.noSpeechSeconds, id: id, send: false)
    }

    private func heard(_ text: String, isFinal: Bool, id: Int) {
        guard mode == .listening, id == listenID else { return }
        // The recognizer keeps reporting the same words while the user is silent. Only new words restart the
        // pause timer; otherwise the pause never ends and the question is never sent on its own.
        let changed = text != transcript
        transcript = text
        if isFinal {
            finishListening(send: true, why: "recognizer final")
        } else if !text.isEmpty, changed {
            armTimer(Self.silenceSeconds, id: id, send: true)
        }
    }

    private func recognitionEnded(_ error: Error?, id: Int) {
        guard mode == .listening, id == listenID else { return }
        let heardNothing = transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        finishListening(send: true, why: "recognizer ended\(error.map { ": \($0.localizedDescription)" } ?? "")")
        if heardNothing, let error {
            note("Voice input stopped: \(error.localizedDescription)")
        }
    }

    private func armTimer(_ seconds: Double, id: Int, send: Bool) {
        silenceTimer?.cancel()
        silenceTimer = Task { [weak self] in
            try? await Task.sleep(for: .seconds(seconds))
            guard !Task.isCancelled, let self, self.mode == .listening, id == self.listenID else { return }
            self.finishListening(send: send, why: send ? "pause" : "nothing said")
        }
    }

    /// Releases the microphone and the audio session, then (optionally) sends the transcript.
    private func finishListening(send: Bool, why: String) {
        guard mode == .listening else { return }
        EventLog.add("voice: listening ended (\(why)), send \(send), heard \(transcript.count) chars, chat ready \(chat?.phase == .ready)")
        listenID += 1
        silenceTimer?.cancel()
        silenceTimer = nil
        capture.stop()
        mode = .idle
        deactivateSessionIfIdle()

        let prompt = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        transcript = ""
        // Nothing sent (silence, an empty tap, an interruption): the hands-free conversation ends here.
        guard send, !prompt.isEmpty, let chat, chat.phase == .ready else { handsFree = false; return }
        sentByVoice = true
        chat.send(prompt)   // turnStarted() runs inside when the turn really starts
        sentByVoice = false
    }

    /// Hands-free: when the answer to a spoken question is over and has been read out (or cut), listen again.
    /// The microphone opens only after the voice has fallen silent, so it never hears the answer itself.
    private func listenAgainIfHandsFree() {
        guard handsFree, !resumeScheduled, answerDone, pending.isEmpty, mode == .idle, !synthesizer.isSpeaking else { return }
        resumeScheduled = true
        let turn = turnID
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(350))
            guard let self else { return }
            self.resumeScheduled = false
            guard self.handsFree, turn == self.turnID, self.answerDone, self.pending.isEmpty, self.mode == .idle,
                  !self.synthesizer.isSpeaking else { return }
            await self.startListening(auto: true)
        }
    }

    // MARK: Speaking

    private func answerPiece(_ piece: String) {
        guard voiceTurn else { return }
        for sentence in chunker.push(piece) { speak(sentence) }
    }

    private func answerFinished() {
        guard voiceTurn else { return }
        if let rest = chunker.flush() { speak(rest) }
        EventLog.add("voice: answer done, \(queuedCount) sentences queued, \(startedCount) started, speak switch \(speakAnswers), cut \(bargedIn)")
        voiceTurn = false
        answerDone = true
        finishSpeakingIfDrained()
    }

    private func speak(_ sentence: String) {
        guard speakAnswers, !bargedIn else { return }
        if mode != .speaking {
            guard mode == .idle else { return }
            do {
                try activateSession()
            } catch {
                // Say why once instead of staying silent without a word.
                if ChatSession.voiceTest { print("TF voice audio session failed: \(error.localizedDescription)") }
                EventLog.add("voice: audio session failed: \(error.localizedDescription)")
                if !notedSpeakFailure {
                    notedSpeakFailure = true
                    note("The answer could not be read aloud: \(error.localizedDescription)")
                }
                return
            }
            mode = .speaking
        }
        let utterance = AVSpeechUtterance(string: sentence)
        utterance.voice = spokenLanguage.voice(for: sentence, fallback: voice)
        utterance.pitchMultiplier = 1.08   // a touch brighter than the flat default
        pending.insert(ObjectIdentifier(utterance))
        synthesizer.speak(utterance)
        queuedCount += 1
        if ChatSession.voiceTest {
            let session = AVAudioSession.sharedInstance()
            let route = session.currentRoute.outputs.map(\.portName).joined(separator: ", ")
            print("TF voice queued \(queuedCount): voice \(utterance.voice?.language ?? "default"), output \(route), volume \(Int(session.outputVolume * 100))%, switch \(speakAnswers)")
        }
        if queuedCount == 1 {
            EventLog.add("voice: first sentence queued, voice \(utterance.voice?.name ?? "system default")")
            checkAudible(voiceName: utterance.voice?.language ?? "system default")
        }
    }

    /// Silence without a reason is the worst outcome: say in the chat when the volume is at zero, or when the
    /// synthesizer accepted a sentence and never began it.
    private func checkAudible(voiceName: String) {
        let session = AVAudioSession.sharedInstance()
        if session.outputVolume < 0.05, !notedVolume {
            notedVolume = true
            note("The answer is being read aloud, but the volume is at zero. Raise it with the side buttons.")
        }
        let turn = turnID
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            guard let self, turn == self.turnID, self.startedCount == 0, !self.bargedIn, self.speakAnswers else { return }
            let route = session.currentRoute.outputs.map(\.portName).joined(separator: ", ")
            EventLog.add("voice: did not start within 5 s")
            self.note("The voice did not start. Output: \(route.isEmpty ? "none" : route), volume \(Int(session.outputVolume * 100))%, voice \(voiceName).")
        }
    }

    /// Ends listening, speaking and the hands-free conversation, without sending anything (the API server takes over
    /// the engine).
    func standDown() {
        handsFree = false
        finishListening(send: false, why: "api server")
        if mode == .speaking || !pending.isEmpty { stopSpeaking() }
    }

    /// Barge-in / mute: cuts speech immediately and skips the rest of the current answer.
    func stopSpeaking() {
        bargedIn = true
        pending.removeAll()
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
        if mode == .speaking { mode = .idle }
        deactivateSessionIfIdle()
    }

    private func utteranceEnded(_ id: ObjectIdentifier) {
        pending.remove(id)
        finishSpeakingIfDrained()
    }

    private func finishSpeakingIfDrained() {
        if mode == .speaking, answerDone, pending.isEmpty { mode = .idle }
        deactivateSessionIfIdle()
        listenAgainIfHandsFree()
    }

    // MARK: Audio session

    private func activateSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothA2DP, .duckOthers])
        try session.setActive(true)
    }

    private func deactivateSessionIfIdle() {
        guard mode == .idle, pending.isEmpty, !synthesizer.isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    @objc private nonisolated func interrupted(_ notification: Notification) {
        if notification.name == AVAudioSession.interruptionNotification,
           let raw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
           AVAudioSession.InterruptionType(rawValue: raw) != .began {
            return
        }
        let name = notification.name.rawValue
        Task { @MainActor in
            if self.mode != .idle { EventLog.add("voice: interrupted (\(name)) while \(self.mode)") }
            self.handsFree = false
            self.finishListening(send: false, why: "interrupted")
            if self.mode == .speaking { self.stopSpeaking() }
        }
    }

    /// The recognizer is the first on-device one in the user's language order. When that is not the
    /// phone's own language, say so once, so listening in another language is not mistaken for support.
    private func noteFallback(_ used: Locale) {
        let own = Locale.current
        guard let usedCode = used.language.languageCode?.identifier,
              let ownCode = own.language.languageCode?.identifier,
              usedCode != ownCode, notedFallback != usedCode else { return }
        notedFallback = usedCode
        let usedName = own.localizedString(forLanguageCode: usedCode) ?? usedCode
        let ownName = own.localizedString(forLanguageCode: ownCode) ?? ownCode
        note("Voice input is listening in \(usedName): on-device speech recognition is not installed for \(ownName). "
             + "Add the language under Settings > General > Keyboard > Dictation.")
    }

    private func note(_ text: String) {
        chat?.messages.append(ChatMessage(role: .note, text: text))
    }
}

extension VoiceChat: AVSpeechSynthesizerDelegate {
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.startedCount += 1
            if self.startedCount == 1 { EventLog.add("voice: speaking started") }
            if ChatSession.voiceTest { print("TF voice started \(self.startedCount)") }
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        if ChatSession.voiceTest { print("TF voice finished one") }
        let id = ObjectIdentifier(utterance)
        Task { @MainActor in self.utteranceEnded(id) }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        if ChatSession.voiceTest { print("TF voice cancelled one") }
        let id = ObjectIdentifier(utterance)
        Task { @MainActor in self.utteranceEnded(id) }
    }
}

/// Mic button sized and coloured to sit next to the send button in the composer bar.
struct VoiceMicButton: View {
    @ObservedObject var voice: VoiceChat
    /// Whether a new voice prompt can be started (the chat is ready for input).
    let canListen: Bool

    var body: some View {
        let active = voice.mode != .idle
        Button { voice.micTapped() } label: {
            Image(systemName: icon)
                .font(.system(size: 19, weight: .semibold))
                .foregroundStyle(active ? .white : (canListen ? TFTheme.lavender : TFTheme.textDim))
                .frame(width: 44, height: 44)
                .background {
                    if voice.mode == .listening {
                        Circle().fill(TFTheme.hotpink)
                    } else if voice.mode == .speaking {
                        Circle().fill(TFTheme.deepMagenta)
                    } else {
                        Circle().fill(TFTheme.surfaceRaised)
                    }
                }
                .shadow(color: active ? TFTheme.magenta.opacity(0.45) : .clear, radius: 6)
        }
        .disabled(!active && !canListen)
        .accessibilityLabel(label)
    }

    private var icon: String {
        switch voice.mode {
        case .idle: return "mic.fill"
        case .listening: return "waveform"
        case .speaking: return "speaker.slash.fill"
        }
    }

    private var label: String {
        switch voice.mode {
        case .idle: return "Talk"
        case .listening: return "Stop listening and send"
        case .speaking: return "Stop speaking"
        }
    }
}
