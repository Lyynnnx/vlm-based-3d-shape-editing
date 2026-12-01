import Foundation
import AVFoundation
import CoreGraphics
import ImageIO
import CoreVideo

let root = URL(fileURLWithPath: "/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing")
let frameDir = root.appendingPathComponent(".presentation-build/duck_frames")
let output = root.appendingPathComponent("output/presentation/duck_turntable.mp4")
let frames = try FileManager.default.contentsOfDirectory(at: frameDir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "png" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
guard frames.count == 48 else { fatalError("Expected 48 frames, got \(frames.count)") }
let writer = try AVAssetWriter(outputURL: output, fileType: .mp4)
let settings: [String: Any] = [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 640, AVVideoHeightKey: 640, AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 4_000_000]]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false
let attributes: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA), kCVPixelBufferWidthKey as String: 640, kCVPixelBufferHeightKey as String: 640]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attributes)
guard writer.canAdd(input) else { fatalError("Cannot add video input") }
writer.add(input)
guard writer.startWriting() else { fatalError("Writer start failed: \(String(describing: writer.error))") }
writer.startSession(atSourceTime: .zero)
for (index, url) in frames.enumerated() {
    while !input.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.01) }
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { fatalError("Cannot read \(url)") }
    var optionalBuffer: CVPixelBuffer?
    guard let pool = adaptor.pixelBufferPool, CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &optionalBuffer) == kCVReturnSuccess, let buffer = optionalBuffer else { fatalError("Cannot allocate buffer") }
    CVPixelBufferLockBaseAddress(buffer, [])
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: 640, height: 640, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmapInfo) else { fatalError("Cannot create context") }
    context.draw(image, in: CGRect(x: 0, y: 0, width: 640, height: 640))
    CVPixelBufferUnlockBaseAddress(buffer, [])
    let time = CMTime(value: Int64(index), timescale: 24)
    guard adaptor.append(buffer, withPresentationTime: time) else { fatalError("Append failed at \(index): \(String(describing: writer.error))") }
}
input.markAsFinished()
let semaphore = DispatchSemaphore(value: 0)
writer.finishWriting { semaphore.signal() }
semaphore.wait()
guard writer.status == .completed else { fatalError("Writer failed: \(String(describing: writer.error))") }
print("WROTE \(output.path)")
