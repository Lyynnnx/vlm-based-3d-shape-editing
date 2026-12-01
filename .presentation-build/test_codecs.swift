import Foundation
import AVFoundation
let d=URL(fileURLWithPath:"/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing/.presentation-build")
for (name,codec) in [("prores",AVVideoCodecType.proRes422),("hevc",AVVideoCodecType.hevc),("jpeg",AVVideoCodecType.jpeg)] {
 let url=d.appendingPathComponent("test_\(name).mov")
 let writer=try AVAssetWriter(outputURL:url,fileType:.mov)
 let input=AVAssetWriterInput(mediaType:.video,outputSettings:[AVVideoCodecKey:codec,AVVideoWidthKey:640,AVVideoHeightKey:640])
 writer.add(input)
 print(name,writer.startWriting(),String(describing:writer.error))
 writer.cancelWriting()
}
