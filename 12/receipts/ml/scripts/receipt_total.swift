import Foundation
import Vision

// Only expose the sum. Multiple distinct fiscal codes are ambiguous.
func receiptTotal(_ path: String) throws -> String? {
    let request = VNDetectBarcodesRequest()
    request.symbologies = [.qr]
    try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([request])
    let codes = Set((request.results ?? []).compactMap { $0.payloadStringValue })
    var totals = [String]()
    for code in codes {
        var query = URLComponents()
        query.percentEncodedQuery = code.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed)
        let fields = Dictionary(grouping: query.queryItems ?? [], by: { $0.name })
        guard ["fn", "i", "fp", "n"].allSatisfy({ key in
            fields[key]?.count == 1 && fields[key]?.first?.value?.range(of: #"^[0-9]+$"#, options: .regularExpression) != nil
        }), fields["s"]?.count == 1, let value = fields["s"]?.first?.value,
           value.range(of: #"^[0-9]{1,9}([.,][0-9]{1,2})?$"#, options: .regularExpression) != nil else { continue }
        let parts = value.replacingOccurrences(of: ",", with: ".").components(separatedBy: ".")
        let fraction = parts.count == 2 ? parts[1] : ""
        totals.append(parts[0] + "." + (fraction + "00").prefix(2))
    }
    return totals.count == 1 ? totals[0] : nil
}

for path in CommandLine.arguments.dropFirst() {
    autoreleasepool {
        print((try? receiptTotal(path)) ?? "-")
    }
}
