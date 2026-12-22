import Foundation
import Vision

struct Receipt: Encodable {
    let image_id: String
    var rec_texts = [String]()
    var rec_scores = [Float]()
    var rec_boxes = [[Double]]()
    var rec_polys = [[[Double]]]()
}

func recognize(_ path: String) throws -> Receipt {
    let url = URL(fileURLWithPath: path)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ru-RU", "en-US"]
    request.usesLanguageCorrection = true
    try VNImageRequestHandler(url: url).perform([request])
    var row = Receipt(image_id: url.deletingPathExtension().lastPathComponent)
    for observation in request.results ?? [] {
        guard let best = observation.topCandidates(1).first else { continue }
        let points = [observation.topLeft, observation.topRight, observation.bottomRight, observation.bottomLeft]
        let box = observation.boundingBox
        row.rec_texts.append(best.string)
        row.rec_scores.append(best.confidence)
        row.rec_boxes.append([box.minX, 1-box.maxY, box.maxX, 1-box.minY].map { Double($0)*2000 })
        row.rec_polys.append(points.map { [Double($0.x)*2000, (1-Double($0.y))*2000] })
    }
    return row
}

for path in CommandLine.arguments.dropFirst() {
    try autoreleasepool {
        var data = try JSONEncoder().encode(recognize(path))
        data.append(10)
        FileHandle.standardOutput.write(data)
    }
}
