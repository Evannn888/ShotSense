// Source-only research probe, not an application backend.
import Foundation
import Vision
import ImageIO

guard CommandLine.arguments.count == 2 else {
    fatalError("Expected frozen local thumbnail input JSON")
}
let started = CFAbsoluteTimeGetCurrent()
let inputData = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
let inputs = try JSONSerialization.jsonObject(with: inputData) as! [[String: String]]
let classification = VNClassifyImageRequest()
classification.revision = VNClassifyImageRequest.supportedRevisions.contains(2) ? 2 : 1
let faceRequest = VNDetectFaceRectanglesRequest()
let taxonomy = try classification.supportedIdentifiers().sorted()
var rows: [[String: Any]] = []
for pass in 0..<2 {
    for input in inputs {
        try autoreleasepool {
            let before = CFAbsoluteTimeGetCurrent()
            let url = URL(fileURLWithPath: input["path"]!)
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw NSError(domain: "Probe", code: 1)
            }
            let decoded = CFAbsoluteTimeGetCurrent()
            let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
            try handler.perform([classification])
            let classified = CFAbsoluteTimeGetCurrent()
            try handler.perform([faceRequest])
            let finished = CFAbsoluteTimeGetCurrent()
            var labels: [[String: Any]] = []
            for observation in classification.results ?? [] {
                var label: [String: Any] = [:]
                label["identifier"] = observation.identifier
                label["score"] = Double(observation.confidence)
                label["minimum_precision_090_for_recall_0"] = observation.hasMinimumPrecision(0.90, forRecall: 0.0)
                labels.append(label)
            }
            var faces: [[String: Any]] = []
            for observation in faceRequest.results ?? [] {
                let box = observation.boundingBox
                let coordinates: [Double] = [Double(box.origin.x), Double(box.origin.y),
                                             Double(box.width), Double(box.height)]
                var face: [String: Any] = [:]
                face["score"] = Double(observation.confidence)
                face["box_bottom_left"] = coordinates
                faces.append(face)
            }
            var row: [String: Any] = [:]
            row["id"] = input["id"]!
            row["pass"] = pass
            row["labels"] = labels
            row["faces"] = faces
            row["decode_ms"] = (decoded-before)*1000
            row["classification_ms"] = (classified-decoded)*1000
            row["face_ms"] = (finished-classified)*1000
            row["total_ms"] = (finished-before)*1000
            rows.append(row)
        }
    }
}
var report: [String: Any] = [:]
report["os"] = ProcessInfo.processInfo.operatingSystemVersionString
report["classification_revision"] = classification.revision
report["classification_supported_revisions"] = Array(VNClassifyImageRequest.supportedRevisions)
report["face_revision"] = faceRequest.revision
report["taxonomy"] = taxonomy
report["rows"] = rows
report["helper_seconds"] = CFAbsoluteTimeGetCurrent()-started
report["scope"] = "Inspected development thumbnails; native precision predicate is not new-domain measured accuracy."
let output = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
FileHandle.standardOutput.write(output)
