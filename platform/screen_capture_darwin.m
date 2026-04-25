// One-shot main-display screenshot via ScreenCaptureKit.
//
// Synchronous from the caller's perspective (semaphore-blocked). Captures the
// entire primary display, all visible windows, native resolution, encoded as
// JPEG quality 0.9. Caller takes ownership of the malloc'd buffer and must
// release it via work_capture_free.
//
// Same Screen Recording TCC permission as `screencapture`; no new grants.

#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>

#define WORK_CAPTURE_TIMEOUT_SECS 5

// Returns 1 if the calling process has Screen Recording (TCC) permission,
// 0 otherwise. For CLI binaries inside an .app bundle invoked via shell exec,
// this is effectively the parent terminal's grant — TCC attributes the
// subprocess to the responsible parent process, not to the bundle itself.
int work_is_screen_recording_trusted(void) {
    return CGPreflightScreenCaptureAccess() ? 1 : 0;
}

int work_capture_screenshot(uint8_t **out_jpeg_data, uint32_t *out_jpeg_len) {
    __block int result = -1;
    __block uint8_t *jpeg_buf = NULL;
    __block uint32_t jpeg_len = 0;

    *out_jpeg_data = NULL;
    *out_jpeg_len = 0;

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    [SCShareableContent getShareableContentWithCompletionHandler:
        ^(SCShareableContent * _Nullable content, NSError * _Nullable error) {
        if (error || content.displays.count == 0) {
            fprintf(stderr, "[work_capture] getShareableContent failed: %s\n",
                    error ? error.localizedDescription.UTF8String : "no displays");
            dispatch_semaphore_signal(sem);
            return;
        }

        SCDisplay *display = content.displays.firstObject;
        SCContentFilter *filter = [[SCContentFilter alloc]
            initWithDisplay:display
            excludingWindows:@[]];

        SCStreamConfiguration *config = [[SCStreamConfiguration alloc] init];
        config.width = display.width;
        config.height = display.height;
        config.pixelFormat = kCVPixelFormatType_32BGRA;
        config.showsCursor = YES;

        [SCScreenshotManager captureImageWithFilter:filter
                                      configuration:config
                                  completionHandler:^(CGImageRef _Nullable image, NSError * _Nullable captureError) {
            if (captureError || !image) {
                fprintf(stderr, "[work_capture] captureImage failed: %s\n",
                        captureError ? captureError.localizedDescription.UTF8String : "nil image");
                dispatch_semaphore_signal(sem);
                return;
            }

            NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:image];
            NSDictionary *props = @{NSImageCompressionFactor: @(0.9)};
            NSData *jpegData = [rep representationUsingType:NSBitmapImageFileTypeJPEG
                                                 properties:props];

            if (jpegData && jpegData.length > 0) {
                jpeg_buf = malloc(jpegData.length);
                if (jpeg_buf) {
                    memcpy(jpeg_buf, jpegData.bytes, jpegData.length);
                    jpeg_len = (uint32_t)jpegData.length;
                    result = 0;
                }
            }

            dispatch_semaphore_signal(sem);
        }];
    }];

    long timeout = dispatch_semaphore_wait(
        sem, dispatch_time(DISPATCH_TIME_NOW, WORK_CAPTURE_TIMEOUT_SECS * NSEC_PER_SEC));
    if (timeout != 0) {
        fprintf(stderr, "[work_capture] timed out\n");
        return -2;
    }

    *out_jpeg_data = jpeg_buf;
    *out_jpeg_len = jpeg_len;
    return result;
}

void work_capture_free(uint8_t *data) {
    if (data) free(data);
}
