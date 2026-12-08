import AppKit
import CoreAI
import CoreAILanguageModels
import Evaluations
import Metal
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class QuantLabAppDelegate: NSObject, NSApplicationDelegate {
    var openOnboardingHandler: (() -> Void)?
    var isUserOpeningDocument = false
    private var pendingLaunchOnboarding = false

    func registerOpenOnboardingHandler(_ handler: @escaping () -> Void) {
        self.openOnboardingHandler = handler
        if pendingLaunchOnboarding {
            pendingLaunchOnboarding = false
            handler()
        }
    }

    func applicationShouldOpenUntitledFile(_ sender: NSApplication) -> Bool {
        QuantLabOnboardingDefaults.hasCompleted()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !QuantLabOnboardingDefaults.hasCompleted() {
            if !flag {
                triggerOnboardingLaunch()
            }
            return false
        }
        return true
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard !QuantLabOnboardingDefaults.hasCompleted() else { return }
        dismissColdOpenPanelsIfNeeded()
        DispatchQueue.main.async { [weak self] in
            self?.dismissColdOpenPanelsIfNeeded()
            self?.triggerOnboardingLaunch()
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
            self?.dismissColdOpenPanelsIfNeeded()
        }
    }

    private func triggerOnboardingLaunch() {
        if let handler = openOnboardingHandler {
            handler()
        } else {
            pendingLaunchOnboarding = true
        }
    }

    private func dismissColdOpenPanelsIfNeeded() {
        guard !QuantLabOnboardingDefaults.hasCompleted(), !isUserOpeningDocument else { return }
        for window in NSApp.windows where window is NSOpenPanel {
            window.orderOut(nil)
            window.close()
        }
    }
}

@main
struct QuantLabApp: App {
    @NSApplicationDelegateAdaptor(QuantLabAppDelegate.self) private var appDelegate
    @AppStorage(QuantLabOnboardingDefaults.hasCompletedKey) private var hasCompletedOnboarding = false

    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.newDocument) private var newDocument
    @Environment(\.openDocument) private var openDocument

    var body: some Scene {
        let _ = registerLaunchBridge()

        DocumentGroup { document in
            ContentView(document: document)
        } makeDocument: { _, _ in
            QuantLabDocument()
        }
        .defaultSize(width: 1520, height: 960)
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Show Welcome & Onboarding…") {
                    openWindow(id: "quantlab-onboarding")
                }
            }
            CommandGroup(before: .help) {
                Button("Show Welcome & Onboarding…") {
                    openWindow(id: "quantlab-onboarding")
                }
                Divider()
            }
        }

        Window("Welcome to QuantLab", id: "quantlab-onboarding") {
            QuantLabOnboardingView(
                onCompleteAndLaunch: {
                    completeOnboardingAndOpenStarter(forceNewDocument: true)
                },
                onSkip: {
                    let needsDocument = NSDocumentController.shared.documents.isEmpty
                    completeOnboardingAndOpenStarter(forceNewDocument: needsDocument)
                },
                onOpenExisting: {
                    openExistingExperimentFromOnboarding()
                }
            )
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultPosition(.center)
    }

    private func registerLaunchBridge() {
        let openAction = openWindow
        DispatchQueue.main.async {
            appDelegate.registerOpenOnboardingHandler {
                openAction(id: "quantlab-onboarding")
            }
        }
    }

    @MainActor
    private func completeOnboardingAndOpenStarter(forceNewDocument: Bool) {
        QuantLabOnboardingDefaults.markCompleted()
        hasCompletedOnboarding = true
        dismissWindow(id: "quantlab-onboarding")

        if forceNewDocument {
            newDocument(contentType: .quantlabExperiment)
        }
    }

    @MainActor
    private func openExistingExperimentFromOnboarding() {
        appDelegate.isUserOpeningDocument = true
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.quantlabExperiment]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Open Experiment"

        let response = panel.runModal()
        appDelegate.isUserOpeningDocument = false

        guard response == .OK, let url = panel.url else {
            return
        }

        QuantLabOnboardingDefaults.markCompleted()
        hasCompletedOnboarding = true
        dismissWindow(id: "quantlab-onboarding")

        Task { @MainActor in
            try? await openDocument(at: url)
        }
    }
}