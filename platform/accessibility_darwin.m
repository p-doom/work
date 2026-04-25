// Minimal ObjC helpers for Accessibility TCC probing and prompting.
//
// `work_is_accessibility_trusted` — just checks, no side effects.
// `work_prompt_accessibility` — checks AND, if not trusted, shows the
//   system prompt (with an "Open System Settings" button that deep-links
//   to the Accessibility pane and pre-adds this process's app bundle).
//
// Both return 1 for trusted, 0 for not.

#import <ApplicationServices/ApplicationServices.h>
#import <Foundation/Foundation.h>

int work_is_accessibility_trusted(void) {
    return AXIsProcessTrusted() ? 1 : 0;
}

int work_prompt_accessibility(void) {
    NSDictionary *options = @{
        (__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES,
    };
    return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options) ? 1 : 0;
}
