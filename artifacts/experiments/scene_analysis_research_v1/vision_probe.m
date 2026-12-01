// Source-only native feasibility probe, not an application backend.
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) return 2;
        CFAbsoluteTime started = CFAbsoluteTimeGetCurrent();
        NSError *error = nil;
        NSData *inputData = [NSData dataWithContentsOfFile:@(argv[1])];
        NSArray *inputs = [NSJSONSerialization JSONObjectWithData:inputData options:0 error:&error];
        if (!inputs || error) return 3;
        VNClassifyImageRequest *classification = [VNClassifyImageRequest new];
        classification.revision = [[VNClassifyImageRequest supportedRevisions] containsIndex:2] ? 2 : 1;
        VNDetectFaceRectanglesRequest *facesRequest = [VNDetectFaceRectanglesRequest new];
        NSArray *taxonomy = [[classification supportedIdentifiersAndReturnError:&error] sortedArrayUsingSelector:@selector(compare:)];
        if (!taxonomy || error) return 4;
        NSMutableArray *rows = [NSMutableArray new];
        for (int pass = 0; pass < 2; pass++) {
            for (NSDictionary *input in inputs) {
                @autoreleasepool {
                    CFAbsoluteTime before = CFAbsoluteTimeGetCurrent();
                    NSURL *url = [NSURL fileURLWithPath:input[@"path"]];
                    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
                    if (!source) return 5;
                    CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
                    CFRelease(source);
                    if (!image) return 6;
                    CFAbsoluteTime decoded = CFAbsoluteTimeGetCurrent();
                    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:image orientation:kCGImagePropertyOrientationUp options:@{}];
                    CGImageRelease(image);
                    if (![handler performRequests:@[classification] error:&error]) {
                        fprintf(stderr, "%s\n", error.description.UTF8String); return 7;
                    }
                    CFAbsoluteTime classified = CFAbsoluteTimeGetCurrent();
                    if (![handler performRequests:@[facesRequest] error:&error]) return 8;
                    CFAbsoluteTime finished = CFAbsoluteTimeGetCurrent();
                    NSMutableArray *labels = [NSMutableArray new];
                    for (VNClassificationObservation *observation in classification.results) {
                        [labels addObject:@{@"identifier":observation.identifier,
                                            @"score":@(observation.confidence),
                                            @"minimum_precision_090_for_recall_0":@([observation hasMinimumPrecision:0.90 forRecall:0.0])}];
                    }
                    NSMutableArray *faces = [NSMutableArray new];
                    for (VNFaceObservation *observation in facesRequest.results) {
                        CGRect box = observation.boundingBox;
                        [faces addObject:@{@"score":@(observation.confidence),
                                           @"box_bottom_left":@[@(box.origin.x),@(box.origin.y),@(box.size.width),@(box.size.height)]}];
                    }
                    [rows addObject:@{@"id":input[@"id"],@"pass":@(pass),@"labels":labels,@"faces":faces,
                                      @"decode_ms":@((decoded-before)*1000),
                                      @"classification_ms":@((classified-decoded)*1000),
                                      @"face_ms":@((finished-classified)*1000),@"total_ms":@((finished-before)*1000)}];
                }
            }
        }
        NSMutableArray *revisions = [NSMutableArray new];
        [[VNClassifyImageRequest supportedRevisions] enumerateIndexesUsingBlock:^(NSUInteger revision, BOOL *stop) {
            [revisions addObject:@(revision)];
        }];
        NSDictionary *report = @{@"os":[NSProcessInfo processInfo].operatingSystemVersionString,
                                  @"classification_revision":@(classification.revision),
                                  @"classification_supported_revisions":revisions,
                                  @"face_revision":@(facesRequest.revision),@"taxonomy":taxonomy,@"rows":rows,
                                  @"helper_seconds":@(CFAbsoluteTimeGetCurrent()-started),
                                  @"scope":@"Inspected development thumbnails; native precision predicate is not new-domain measured accuracy."};
        NSData *output = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys error:&error];
        if (!output || error) return 9;
        [[NSFileHandle fileHandleWithStandardOutput] writeData:output];
    }
    return 0;
}
