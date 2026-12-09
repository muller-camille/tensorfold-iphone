import SwiftUI
import UIKit

struct Bubble: View {
    let message: ChatMessage
    let modelName: String
    let isStreaming: Bool

    var body: some View {
        switch message.role {
        case .note:
            Text(message.text)
                .font(.caption)
                .foregroundStyle(TFTheme.textMuted)
                .padding(.horizontal, 12).padding(.vertical, 6)
                .background(TFTheme.surfaceRaised.opacity(0.85), in: Capsule())
                .overlay(Capsule().stroke(TFTheme.border, lineWidth: 1))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 4)
        case .user:
            HStack {
                Spacer(minLength: 48)
                Text(message.text)
                    .font(.body)
                    .foregroundStyle(.white)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14).padding(.vertical, 10)
                    .background(TFTheme.userBubbleGradient, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(Color.white.opacity(0.14), lineWidth: 0.75))
                    .shadow(color: TFTheme.deepMagenta.opacity(0.28), radius: 8, y: 3)
            }
        case .assistant:
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        TensorFoldLogoIcon(size: 15)
                        Text(modelName)
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(TFTheme.lavender.opacity(0.9))
                        if isStreaming {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(TFTheme.hotpink)
                        }
                    }
                    if message.text.isEmpty {
                        Text("Thinking...")
                            .font(.body)
                            .foregroundStyle(TFTheme.textMuted)
                            .italic()
                    } else {
                        Text(message.text)
                            .font(.body)
                            .lineSpacing(3)
                            .foregroundStyle(TFTheme.textSoft)
                            .textSelection(.enabled)
                    }
                }
                .padding(.horizontal, 14).padding(.vertical, 11)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                .contextMenu {
                    if !message.text.isEmpty {
                        Button { UIPasteboard.general.string = message.text } label: {
                            Label("Copy reply", systemImage: "doc.on.doc")
                        }
                    }
                }
                Spacer(minLength: 28)
            }
        }
    }
}

struct ContentView: View {
    @StateObject var chat = ChatSession()
    @StateObject var voice = VoiceChat()
    @StateObject var server = APIServer()
    @Environment(\.scenePhase) private var scenePhase
    @State var input = ""
    @State var showCheck = false
    @ObservedObject var downloads = ModelDownloadCenter.shared
    @State var downloadFamily: ModelFamily?
    @State var showModels = false
    @State var showAcknowledgements = false
    @State var showServer = false
    @FocusState var focused: Bool

    private let starterPrompts = [
        "Explain why the sky is blue in 3 simple sentences.",
        "Write a clean Swift function to check palindromes.",
        "Plan a 2-day weekend itinerary in Helsinki."
    ]

    var body: some View {
        NavigationStack {
            ZStack {
                backgroundBackdrop
                VStack(spacing: 0) {
                    ScrollViewReader { proxy in
                        ScrollView {
                            if chat.messages.isEmpty {
                                placeholder
                                    .frame(maxWidth: .infinity)
                                    .padding(.horizontal, 20)
                                    .padding(.top, 24)
                                    .padding(.bottom, 16)
                            } else {
                                LazyVStack(spacing: 12) {
                                    ForEach(chat.messages) { msg in
                                        let streaming = chat.phase == .generating && msg.id == chat.messages.last?.id
                                        Bubble(message: msg, modelName: chat.selectedModel.displayName, isStreaming: streaming)
                                            .id(msg.id)
                                    }
                                    Color.clear.frame(height: 6).id("end")
                                }
                                .padding(.horizontal, 14)
                                .padding(.top, 12)
                            }
                        }
                        .scrollDismissesKeyboard(.interactively)
                        .onChange(of: chat.messages.last?.text) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                        .onChange(of: chat.messages.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                    }

                    telemetryBar
                    if chat.serverActive {
                        ServerBanner(server: server) { showServer = true }
                    } else {
                        composerBar
                    }
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbarBackground(TFTheme.bg.opacity(0.92), for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Menu {
                        ForEach(ModelFamily.offered) { family in
                            Button {
                                chat.switchModel(to: family)
                                if offersDownload(family) { downloadFamily = family }
                            } label: {
                                let installed = chat.availableModels.contains(family)
                                let label = installed ? family.displayName : "\(family.displayName) (\(downloads.pickerNote(family)))"
                                if family == chat.selectedModel {
                                    Label(label, systemImage: "checkmark")
                                } else {
                                    Text(label)
                                }
                            }
                        }
                    } label: {
                        VStack(spacing: 1) {
                            HStack(spacing: 4) {
                                Text(chat.selectedModel.displayName)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.white)
                                Image(systemName: "chevron.down")
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundStyle(TFTheme.lavender.opacity(0.8))
                            }
                            HStack(spacing: 4) {
                                TensorFoldLogoIcon(size: 13)
                                Text("Powered by TensorFold · iPhone")
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundStyle(TFTheme.textMuted)
                                ThinkOffHeartIcon(size: 11)
                            }
                        }
                    }
                    .disabled(chat.phase == .generating || chat.phase == .loading || chat.serverActive)
                }
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        chat.newChat()
                    } label: {
                        Image(systemName: "square.and.pencil")
                            .font(.system(size: 15, weight: .medium))
                    }
                    .tint(TFTheme.lavender)
                    .disabled(chat.phase != .ready || chat.messages.isEmpty || chat.serverActive)
                    .accessibilityLabel("New chat")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Menu {
                        Toggle("Sampling (T 0.7)", isOn: $chat.sampling)
                        Toggle("Speak answers aloud", isOn: $voice.speakAnswers)
                        Menu("Voice") {
                            Button {
                                voice.voiceIdentifier = nil
                            } label: {
                                Label("Automatic", systemImage: voice.voiceIdentifier == nil ? "checkmark" : "")
                            }
                            ForEach(voice.voiceChoices, id: \.identifier) { v in
                                Button {
                                    voice.voiceIdentifier = v.identifier
                                } label: {
                                    Label("\(v.name) (\(v.language), \(SpokenLanguage.qualityName(v)))",
                                          systemImage: voice.voiceIdentifier == v.identifier ? "checkmark" : "")
                                }
                            }
                        }
                        Menu("Expert cache (\(EngineMemory.formatMB(chat.cacheMB)))") {
                            ForEach(chat.selectedModel.cacheChoicesMB, id: \.self) { mb in
                                Button {
                                    chat.updateCacheMB(mb)
                                } label: {
                                    if mb == chat.cacheMB {
                                        Label(EngineMemory.formatMB(mb), systemImage: "checkmark")
                                    } else {
                                        Text(EngineMemory.formatMB(mb))
                                    }
                                }
                            }
                        }
                        .disabled(chat.phase == .generating || chat.phase == .loading || chat.serverActive)
                        Divider()
                        Button {
                            showCheck = true
                            chat.greedyCheck()
                        } label: {
                            Label("Run greedy check", systemImage: "checkmark.shield")
                        }
                        .disabled(chat.phase == .generating || chat.phase == .loading || chat.serverActive)
                        if !chat.checkLines.isEmpty {
                            Button {
                                showCheck = true
                            } label: {
                                Label("Last check result", systemImage: "doc.text.magnifyingglass")
                            }
                        }
                        Divider()
                        Button {
                            showModels = true
                        } label: {
                            Label("Models", systemImage: "arrow.down.circle")
                        }
                        Button {
                            showServer = true
                        } label: {
                            Label(server.enabled ? "API server (on)" : "API server", systemImage: "network")
                        }
                        Button {
                            showAcknowledgements = true
                        } label: {
                            Label("Acknowledgements", systemImage: "doc.plaintext")
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundStyle(TFTheme.lavender)
                    }
                }
            }
            .sheet(isPresented: $showCheck) {
                NavigationStack {
                    ZStack {
                        TFTheme.bg.ignoresSafeArea()
                        ScrollView {
                            let bodyText = chat.checkLines.joined(separator: "\n")
                            VStack(alignment: .leading, spacing: 12) {
                                HStack(spacing: 8) {
                                    TensorFoldLogoIcon(size: 18)
                                    Text(chat.checking ? "Verifying greedy reference..." : (chat.checkMatched ? "Reference Match" : "Check Output"))
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(chat.checking ? TFTheme.lavender : (chat.checkMatched ? Color.green : TFTheme.hotpink))
                                }
                                Text(bodyText)
                                    .font(.system(.footnote, design: .monospaced))
                                    .foregroundStyle(TFTheme.textSoft)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .padding(16)
                            .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                            .padding()
                        }
                    }
                    .navigationTitle("Greedy check")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbarColorScheme(.dark, for: .navigationBar)
                    .toolbar {
                        ToolbarItem(placement: .topBarLeading) {
                            if !chat.checkLines.isEmpty {
                                Button("Copy") { UIPasteboard.general.string = chat.checkLines.joined(separator: "\n") }
                                    .tint(TFTheme.lavender)
                            }
                        }
                        ToolbarItem(placement: .topBarTrailing) {
                            Button("Done") { showCheck = false }
                                .tint(TFTheme.hotpink)
                        }
                    }
                }
                .preferredColorScheme(.dark)
            }
            .sheet(item: $downloadFamily) { family in
                ModelDownloadSheet(family: family, chat: chat, downloads: downloads)
            }
            .sheet(isPresented: $showModels) { ModelsSheet(chat: chat, downloads: downloads) }
            .sheet(isPresented: $showAcknowledgements) { AcknowledgementsView(downloads: downloads) }
            .sheet(isPresented: $showServer) { ServerSheet(server: server, chat: chat) }
            .onChange(of: downloads.changes) { _, _ in modelsChanged() }
        }
        .preferredColorScheme(.dark)
        .onAppear {
            voice.attach(chat)
            chat.load()
            server.attach(chat)
        }
        .onChange(of: voice.transcript) { _, heard in input = heard }
        .onChange(of: chat.serverActive) { _, serving in
            if serving {
                voice.standDown()
                focused = false
                input = ""
            }
        }
        // iOS stops a background app's GPU work: the server pauses in the background and resumes in front.
        .onChange(of: scenePhase) { _, phase in server.appActive(phase != .background) }
    }

    private var backgroundBackdrop: some View {
        ZStack {
            TFTheme.bg
            RadialGradient(
                colors: [TFTheme.magenta.opacity(0.13), Color.clear],
                center: UnitPoint(x: 0.5, y: 0.02),
                startRadius: 10,
                endRadius: 340
            )
            RadialGradient(
                colors: [TFTheme.deepMagenta.opacity(0.09), Color.clear],
                center: UnitPoint(x: 0.88, y: 0.92),
                startRadius: 10,
                endRadius: 280
            )
        }
        .ignoresSafeArea()
    }

    private var statusDotColor: Color {
        switch chat.phase {
        case .ready: return Color(red: 0.30, green: 0.85, blue: 0.52)
        case .generating: return TFTheme.magenta
        case .loading, .idle: return TFTheme.hotpink
        case .failed: return Color.red
        }
    }

    @ViewBuilder private var telemetryBar: some View {
        if !chat.status.isEmpty {
            HStack(spacing: 7) {
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 6, height: 6)
                    .shadow(color: statusDotColor.opacity(0.7), radius: 3)
                Text(chat.status)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(TFTheme.textMuted)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 12).padding(.vertical, 6)
            .background(TFTheme.surface.opacity(0.82))
            .overlay(alignment: .top) { Rectangle().fill(TFTheme.border).frame(height: 0.5) }
        }
    }

    private var composerBar: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField("Message \(chat.selectedModel.shortName)...", text: $input, axis: .vertical)
                .lineLimit(1...5)
                .font(.body)
                .foregroundStyle(.white)
                .tint(TFTheme.hotpink)
                .focused($focused)
                .disabled(chat.phase != .ready)
                .onSubmit(send)
                .padding(.vertical, 8)
                .padding(.leading, 14)

            VoiceMicButton(voice: voice, canListen: chat.phase == .ready)
                .padding(.vertical, -1)
                .padding(.trailing, -6)

            if chat.phase == .generating {
                Button { if chat.stop() { voice.stopSpeaking() } } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(.white)
                        .frame(width: 34, height: 34)
                        .background(TFTheme.deepMagenta, in: Circle())
                        .shadow(color: TFTheme.magenta.opacity(0.4), radius: 6)
                }
                .padding(4)
                .accessibilityLabel("Stop generating")
            } else {
                let canSend = chat.phase == .ready && !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                Button(action: send) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(canSend ? .white : TFTheme.textDim)
                        .frame(width: 34, height: 34)
                        .background {
                            if canSend {
                                Circle().fill(TFTheme.userBubbleGradient)
                            } else {
                                Circle().fill(TFTheme.surfaceRaised)
                            }
                        }
                }
                .disabled(!canSend)
                .padding(4)
                .accessibilityLabel("Send message")
            }
        }
        .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .stroke(focused ? TFTheme.hotpink.opacity(0.55) : TFTheme.border, lineWidth: 1)
        )
        .padding(.horizontal, 12)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(TFTheme.bg.opacity(0.95))
    }

    @ViewBuilder var placeholder: some View {
        VStack(spacing: 16) {
            ZStack {
                Circle()
                    .fill(TFTheme.magenta.opacity(0.14))
                    .frame(width: 78, height: 78)
                    .blur(radius: 10)
                Circle()
                    .fill(TFTheme.surface)
                    .frame(width: 64, height: 64)
                    .overlay(Circle().stroke(TFTheme.hotpink.opacity(0.35), lineWidth: 1))
                TensorFoldLogoIcon(size: 46)
            }

            VStack(spacing: 6) {
                Text(chat.selectedModel.displayName)
                    .font(.title2.weight(.bold))
                    .foregroundStyle(.white)

                HStack(spacing: 6) {
                    TensorFoldLogoIcon(size: 15)
                    Text("Powered by TensorFold, iPhone edition")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(TFTheme.lavender)
                    ThinkOffHeartIcon(size: 12)
                }
                .padding(.horizontal, 12).padding(.vertical, 5)
                .background(TFTheme.surfaceRaised, in: Capsule())
                .overlay(Capsule().stroke(TFTheme.hotpink.opacity(0.32), lineWidth: 1))

                Text("\(chat.selectedModel.specSubtitle) · Cache \(EngineMemory.formatMB(chat.cacheMB))")
                    .font(.caption)
                    .foregroundStyle(TFTheme.textMuted)
                    .padding(.top, 2)
            }

            // Quick model switcher pills
            HStack(spacing: 8) {
                ForEach(ModelFamily.offered) { family in
                    let selected = family == chat.selectedModel
                    Button {
                        chat.switchModel(to: family)
                    } label: {
                        Text(family.displayName)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(selected ? .white : TFTheme.textMuted)
                            .padding(.horizontal, 12).padding(.vertical, 7)
                            .background {
                                if selected {
                                    Capsule().fill(TFTheme.userBubbleGradient)
                                } else {
                                    Capsule().fill(TFTheme.surface)
                                }
                            }
                            .overlay(Capsule().stroke(selected ? Color.white.opacity(0.2) : TFTheme.border, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(chat.phase == .loading || chat.phase == .generating)
                }
            }

            switch chat.phase {
            case .idle, .loading:
                HStack(spacing: 10) {
                    ProgressView()
                        .tint(TFTheme.hotpink)
                    Text("Loading \(chat.selectedModel.shortName) weights...")
                        .font(.subheadline)
                        .foregroundStyle(TFTheme.textSoft)
                }
                .padding(.horizontal, 16).padding(.vertical, 12)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(TFTheme.border, lineWidth: 1))

            case .failed(let why):
                VStack(spacing: 12) {
                    Text(why)
                        .font(.footnote)
                        .foregroundStyle(TFTheme.textSoft)
                        .multilineTextAlignment(.center)
                    Button {
                        chat.load()
                    } label: {
                        Text("Retry")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 22).padding(.vertical, 9)
                            .background(TFTheme.userBubbleGradient, in: Capsule())
                    }
                    if offersDownload(chat.selectedModel) {
                        Button {
                            downloadFamily = chat.selectedModel
                        } label: {
                            Text(downloads.snapshot(chat.selectedModel).phase == .idle
                                 ? "Download \(chat.selectedModel.shortName)"
                                 : "\(chat.selectedModel.shortName): \(downloads.pickerNote(chat.selectedModel))")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(TFTheme.lavender)
                        }
                    }
                }
                .padding(16)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color.red.opacity(0.35), lineWidth: 1))

            case .ready where chat.serverActive:
                Text("The API server is using the model. Turn it off to chat here.")
                    .font(.footnote)
                    .foregroundStyle(TFTheme.textMuted)
                    .multilineTextAlignment(.center)

            case .ready:
                VStack(spacing: 8) {
                    ForEach(starterPrompts, id: \.self) { prompt in
                        Button {
                            chat.send(prompt)
                        } label: {
                            HStack(spacing: 10) {
                                Text(prompt)
                                    .font(.subheadline)
                                    .foregroundStyle(TFTheme.textSoft)
                                    .multilineTextAlignment(.leading)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                Image(systemName: "arrow.up.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(TFTheme.hotpink.opacity(0.85))
                            }
                            .padding(.horizontal, 14).padding(.vertical, 11)
                            .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.top, 2)

            case .generating:
                EmptyView()
            }
        }
    }

    func send() {
        guard chat.phase == .ready else { return }
        // Sending while the mic is still listening is a spoken question: let the voice layer send it,
        // so the microphone is released and the answer is read aloud like any other voice turn.
        if voice.mode == .listening {
            voice.micTapped()
            return
        }
        chat.send(input)
        input = ""
    }
}
