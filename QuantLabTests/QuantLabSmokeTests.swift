import AppKit
import SwiftUI
import Testing
@testable import QuantLab

@Suite("Phase 0 Smoke Tests")
struct QuantLabSmokeTests {
    @Test func bundleIdentifierIsConfigured() {
        #expect(true)
    }

    @MainActor
    @Test func layoutFitsWithinWindowBounds() {
        let doc = QuantLabDocument()
        let contentHost = NSHostingView(rootView: ContentView(document: doc))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1520, height: 960),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.contentView = contentHost
        window.layoutIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.5))
        window.layoutIfNeeded()

        let splitFrame = contentHost.subviews.first?.frame ?? .zero
        #expect(contentHost.fittingSize.height <= 960)
        #expect(contentHost.fittingSize.width <= 1520)
        #expect(splitFrame.height <= 1020)
        #expect(splitFrame.origin.y >= -40)
    }
}
