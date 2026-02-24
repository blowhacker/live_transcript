import AVFoundation
import CoreMedia
import Foundation
import ScreenCaptureKit

// MARK: - Configuration

let outputSampleRate: Double = 16000
let outputChannels: UInt32 = 1
let outputBitDepth: UInt32 = 16

// MARK: - Audio Stream Delegate

class AudioOutputDelegate: NSObject, SCStreamOutput {
    private let converter: AVAudioConverter?
    private let outputFormat: AVAudioFormat

    override init() {
        self.outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: outputSampleRate,
            channels: AVAudioChannelCount(outputChannels),
            interleaved: true
        )!
        self.converter = nil
        super.init()
    }

    func stream(
        _ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .audio else { return }
        guard sampleBuffer.isValid else { return }
        guard let formatDesc = sampleBuffer.formatDescription else { return }

        let sourceFormat = AVAudioFormat(cmAudioFormatDescription: formatDesc)

        guard let blockBuffer = sampleBuffer.dataBuffer else { return }
        var totalLength = 0
        var dataPointer: UnsafeMutablePointer<Int8>?
        let status = CMBlockBufferGetDataPointer(
            blockBuffer, atOffset: 0, lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength, dataPointerOut: &dataPointer)
        guard status == kCMBlockBufferNoErr, let dataPointer = dataPointer else { return }

        // Create source PCM buffer
        let frameCount = totalLength / Int(sourceFormat.streamDescription.pointee.mBytesPerFrame)
        guard
            let sourceBuf = AVAudioPCMBuffer(
                pcmFormat: sourceFormat, frameCapacity: AVAudioFrameCount(frameCount))
        else { return }
        sourceBuf.frameLength = AVAudioFrameCount(frameCount)

        // Copy raw data into the source buffer
        if let floatData = sourceBuf.floatChannelData {
            let channelCount = Int(sourceFormat.channelCount)
            if sourceFormat.isInterleaved {
                memcpy(floatData[0], dataPointer, totalLength)
            } else {
                let bytesPerFrame = Int(
                    sourceFormat.streamDescription.pointee.mBytesPerFrame)
                let framesPerChannel = frameCount
                for ch in 0..<channelCount {
                    memcpy(
                        floatData[ch], dataPointer + ch * framesPerChannel * bytesPerFrame,
                        framesPerChannel * bytesPerFrame)
                }
            }
        }

        // Convert to 16kHz mono Int16
        guard
            let converter = AVAudioConverter(
                from: sourceFormat, to: outputFormat)
        else { return }

        let ratio = outputSampleRate / sourceFormat.sampleRate
        let outputFrameCount = AVAudioFrameCount(Double(frameCount) * ratio)
        guard
            let outputBuf = AVAudioPCMBuffer(
                pcmFormat: outputFormat, frameCapacity: outputFrameCount)
        else { return }

        var error: NSError?
        var isDone = false
        converter.convert(to: outputBuf, error: &error) { _, outStatus in
            if isDone {
                outStatus.pointee = .noDataNow
                return nil
            }
            isDone = true
            outStatus.pointee = .haveData
            return sourceBuf
        }

        if let error = error {
            FileHandle.standardError.write(
                Data("Conversion error: \(error)\n".utf8))
            return
        }

        // Write raw PCM Int16 bytes to stdout
        guard let int16Data = outputBuf.int16ChannelData else { return }
        let byteCount = Int(outputBuf.frameLength) * MemoryLayout<Int16>.size
        let data = Data(bytes: int16Data[0], count: byteCount)
        FileHandle.standardOutput.write(data)
    }
}

// MARK: - Main

func run() async throws {
    // Parse optional --app argument to filter by app name
    var targetAppName: String? = nil
    let args = CommandLine.arguments
    if let idx = args.firstIndex(of: "--app"), idx + 1 < args.count {
        targetAppName = args[idx + 1]
    }

    // Get shareable content
    let content = try await SCShareableContent.excludingDesktopWindows(
        false, onScreenWindowsOnly: false)

    // Find target display (main display)
    guard let display = content.displays.first else {
        FileHandle.standardError.write(Data("No displays found\n".utf8))
        exit(1)
    }

    // Build content filter
    let filter: SCContentFilter
    if let appName = targetAppName {
        // Filter to a specific app
        let matchingApps = content.applications.filter {
            $0.applicationName.localizedCaseInsensitiveContains(appName)
        }
        if matchingApps.isEmpty {
            let available = content.applications.map { $0.applicationName }.joined(
                separator: ", ")
            FileHandle.standardError.write(
                Data(
                    "App '\(appName)' not found. Available: \(available)\n"
                        .utf8))
            exit(1)
        }
        FileHandle.standardError.write(
            Data(
                "Capturing audio from: \(matchingApps.map { $0.applicationName }.joined(separator: ", "))\n"
                    .utf8))
        filter = SCContentFilter(display: display, including: matchingApps, exceptingWindows: [])
    } else {
        // Capture all system audio
        FileHandle.standardError.write(
            Data("Capturing all system audio\n".utf8))
        filter = SCContentFilter(
            display: display, excludingApplications: [], exceptingWindows: [])
    }

    // Configure the stream
    let config = SCStreamConfiguration()
    config.capturesAudio = true
    config.excludesCurrentProcessAudio = true
    config.sampleRate = Int(outputSampleRate)
    config.channelCount = Int(outputChannels)

    // We don't need video
    config.width = 2
    config.height = 2
    config.minimumFrameInterval = CMTime(value: 1, timescale: 1)  // 1 fps minimum

    let stream = SCStream(filter: filter, configuration: config, delegate: nil)
    let delegate = AudioOutputDelegate()
    try stream.addStreamOutput(delegate, type: .audio, sampleHandlerQueue: .global(qos: .userInteractive))

    try await stream.startCapture()
    FileHandle.standardError.write(Data("Audio capture started. Streaming PCM to stdout...\n".utf8))

    // Handle SIGINT/SIGTERM for graceful shutdown
    let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)

    // Use a continuation to keep the async function alive until signal
    await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
        sigintSource.setEventHandler {
            Task {
                try? await stream.stopCapture()
                FileHandle.standardError.write(Data("\nAudio capture stopped.\n".utf8))
                continuation.resume()
            }
        }
        sigtermSource.setEventHandler {
            Task {
                try? await stream.stopCapture()
                FileHandle.standardError.write(Data("\nAudio capture stopped.\n".utf8))
                continuation.resume()
            }
        }
        sigintSource.resume()
        sigtermSource.resume()
    }
}

// Entry point
@main
struct AudioCaptureMain {
    static func main() async {
        do {
            try await run()
        } catch {
            FileHandle.standardError.write(Data("Error: \(error)\n".utf8))
            Foundation.exit(1)
        }
    }
}
