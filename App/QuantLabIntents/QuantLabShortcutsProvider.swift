import AppIntents

/// Exposes QuantLab Shortcuts & Siri phrases in macOS Spotlight and Shortcuts.
public struct QuantLabShortcutsProvider: AppShortcutsProvider {
    public static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: ShowBenchmarkSummaryIntent(),
            phrases: [
                "Show compression summary in \(.applicationName)",
                "Check quantization recipe in \(.applicationName)",
            ],
            shortTitle: "QuantLab Summary",
            systemImageName: "cpu"
        )

        AppShortcut(
            intent: RunCompressionJobIntent(),
            phrases: [
                "Run compression check in \(.applicationName)",
                "Evaluate quantized model in \(.applicationName)",
            ],
            shortTitle: "Run Compression Check",
            systemImageName: "waveform.path.ecg"
        )
    }
}
