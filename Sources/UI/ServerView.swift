import SwiftUI
import UIKit

/// The API server's sheet: switch, where to reach it, the key, an example request, what it has served.
struct ServerSheet: View {
    @ObservedObject var server: APIServer
    @ObservedObject var chat: ChatSession
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ZStack {
                TFTheme.bg.ignoresSafeArea()
                ScrollView {
                    VStack(spacing: 12) {
                        switchCard
                        if server.enabled { addressCard }
                        keyCard
                        if server.enabled { exampleCard }
                        if !server.log.isEmpty { logCard }
                        notesCard
                    }
                    .padding()
                }
            }
            .navigationTitle("API server")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }.tint(TFTheme.hotpink)
                }
            }
            .onAppear { server.refreshAddresses() }
        }
        .preferredColorScheme(.dark)
    }

    private var switchCard: some View {
        TFCard(title: "OpenAI and Ollama compatible API") {
            Toggle(isOn: Binding(get: { server.enabled }, set: { $0 ? server.start() : server.stop() })) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(server.enabled ? "Serving \(chat.selectedModel.displayName)" : "Off")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                    Text(stateText)
                        .font(.caption)
                        .foregroundStyle(stateColor)
                }
            }
            .tint(TFTheme.deepMagenta)
            .disabled(!server.enabled && chat.phase == .generating)
            if server.waiting > 0 {
                Text(server.waiting == 1 ? "Answering a request" : "Answering a request, \(server.waiting - 1) waiting")
                    .font(.caption)
                    .foregroundStyle(TFTheme.lavender)
            }
        }
    }

    private var stateText: String {
        switch server.state {
        case .off: return "Other devices on this network can use the model while the app stays open."
        case .starting: return "Starting on port \(APIServer.port)..."
        case .listening:
            switch chat.phase {
            case .ready: return "Listening on port \(APIServer.port) · \(server.served) requests served"
            case .failed(let why): return "Listening, but the model did not load: \(why)"
            default: return "Listening; the model is still loading (requests get 503 until it is ready)"
            }
        case .waiting(let why): return "Waiting: \(why)"
        case .failed(let why): return "Not listening: \(why)"
        }
    }

    private var stateColor: Color {
        switch server.state {
        case .listening: return chat.phase == .ready ? Color(red: 0.30, green: 0.85, blue: 0.52) : TFTheme.hotpink
        case .failed: return .red
        default: return TFTheme.textMuted
        }
    }

    private var addressCard: some View {
        TFCard(title: "Base URL") {
            if server.addresses.isEmpty {
                Text("No Wi-Fi or Personal Hotspot address. Join a Wi-Fi network, or turn on Personal Hotspot and connect the other device to it.")
                    .font(.footnote)
                    .foregroundStyle(TFTheme.textSoft)
            }
            ForEach(server.addresses) { address in
                CopyRow(label: "\(address.kind) · OpenAI, llama.cpp clients", value: address.baseURL)
                CopyRow(label: "\(address.kind) · Ollama clients", value: address.ollamaURL)
            }
            Button {
                server.refreshAddresses()
            } label: {
                Label("Refresh addresses", systemImage: "arrow.clockwise").font(.caption)
            }
            .tint(TFTheme.lavender)
        }
    }

    private var keyCard: some View {
        TFCard(title: "API key") {
            Toggle("Require the key", isOn: $server.requireKey)
                .font(.footnote)
                .foregroundStyle(TFTheme.textSoft)
                .tint(TFTheme.deepMagenta)
            if server.requireKey {
                CopyRow(label: "Bearer", value: server.apiKey)
                Button {
                    server.newKey()
                } label: {
                    Label("New key", systemImage: "key").font(.caption)
                }
                .tint(TFTheme.lavender)
            } else {
                Text("Anyone on this network can use the model.")
                    .font(.caption)
                    .foregroundStyle(TFTheme.hotpink)
            }
            Text("Most Ollama apps and the ollama command send no key: turn the key off for them, on a network you trust.")
                .font(.caption)
                .foregroundStyle(TFTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var exampleCard: some View {
        let base = server.addresses.first?.baseURL ?? "http://PHONE:\(APIServer.port)/v1"
        let ollama = server.addresses.first?.ollamaURL ?? "http://PHONE:\(APIServer.port)"
        let auth = server.requireKey ? " \\\n  -H 'Authorization: Bearer \(server.apiKey)'" : ""
        let curl = "curl \(base)/chat/completions" + auth + " \\\n  -H 'Content-Type: application/json' \\\n"
            + "  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":true}'"
        let ollamaHost = ollama.replacingOccurrences(of: "http://", with: "")
        let ollamaRun = server.requireKey
            ? "curl \(ollama)/api/chat -H 'Authorization: Bearer \(server.apiKey)' \\\n  -d '{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'"
            : "OLLAMA_HOST=\(ollamaHost) ollama run qwen4 \"Hello!\""
        return TFCard(title: "Try it from another device") {
            example(curl)
            Text("Any OpenAI client works: base URL \(base), model \"\(chat.modelID)\" (any name is accepted).")
                .font(.caption)
                .foregroundStyle(TFTheme.textMuted)
            example(ollamaRun)
            Text("Ollama clients: server \(ollama), any model name.")
                .font(.caption)
                .foregroundStyle(TFTheme.textMuted)
        }
    }

    private func example(_ text: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(text)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(TFTheme.textSoft)
                .textSelection(.enabled)
            Button {
                UIPasteboard.general.string = text
            } label: {
                Label("Copy", systemImage: "doc.on.doc").font(.caption)
            }
            .tint(TFTheme.lavender)
        }
    }

    private var logCard: some View {
        TFCard(title: "Recent requests") {
            ForEach(server.log) { line in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(line.time, format: .dateTime.hour().minute().second())
                        .foregroundStyle(TFTheme.textDim)
                    Text(line.text)
                        .foregroundStyle(line.failed ? TFTheme.hotpink : TFTheme.textSoft)
                }
                .font(.system(size: 11, design: .monospaced))
            }
        }
    }

    private var notesCard: some View {
        TFCard(title: "How it works") {
            VStack(alignment: .leading, spacing: 6) {
                note("Keep the app open: iOS does not let apps use the GPU in the background, so the server pauses when you leave the app and resumes when you return. The screen stays on while it serves.")
                note("One request at a time; others wait their turn. The app's own chat is paused while the server is on.")
                note("A request that continues the previous conversation only has its new message read, so follow-ups answer quickly. A different conversation is read from the start.")
                note("Text chat only. OpenAI: POST /v1/chat/completions, GET /v1/models. Ollama: /api/chat, /api/generate, /api/tags, /api/show, /api/ps. No raw prompts, images, tool calls, structured output, embeddings or model downloads.")
                note("Context: \(ChatSession.contextTokens) tokens per conversation on this \(DeviceProfile.current.summary).")
            }
        }
    }

    private func note(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .foregroundStyle(TFTheme.textMuted)
            .fixedSize(horizontal: false, vertical: true)
    }
}

private struct CopyRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 1) {
                Text(label)
                    .font(.caption2)
                    .foregroundStyle(TFTheme.textMuted)
                Text(value)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.white)
                    .textSelection(.enabled)
                    .lineLimit(2)
                    .minimumScaleFactor(0.8)
            }
            Spacer()
            Button {
                UIPasteboard.general.string = value
            } label: {
                Image(systemName: "doc.on.doc")
            }
            .tint(TFTheme.lavender)
            .accessibilityLabel("Copy \(label)")
        }
    }
}

/// Takes the composer's place while the server owns the engine.
struct ServerBanner: View {
    @ObservedObject var server: APIServer
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            HStack(spacing: 10) {
                Image(systemName: "network")
                    .foregroundStyle(TFTheme.hotpink)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                    Text(server.addresses.first?.baseURL ?? "No network address yet")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(TFTheme.textMuted)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(TFTheme.lavender)
            }
            .padding(.horizontal, 14).padding(.vertical, 11)
            .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(TFTheme.hotpink.opacity(0.4), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .padding(.horizontal, 12)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(TFTheme.bg.opacity(0.95))
    }

    private var title: String {
        if server.waiting > 0 { return "API server · answering" }
        if case .listening = server.state { return "API server on · \(server.served) served" }
        return "API server starting"
    }
}
