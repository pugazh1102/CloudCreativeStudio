import {Config} from '@remotion/cli/config';

/**
 * Reuse the exact same Chromium binary installed for Playwright so
 * Colab/Kaggle never downloads Chromium twice (~400MB saved per session).
 */
const sharedBrowser =
  process.env.SHARED_CHROMIUM_EXECUTABLE ||
  process.env.REMOTION_BROWSER_EXECUTABLE ||
  process.env.PUPPETEER_EXECUTABLE_PATH;

if (sharedBrowser) {
  Config.setBrowserExecutable(sharedBrowser);
}

Config.setVideoImageFormat('png');
Config.setOverwriteOutput(true);
Config.setConcurrency(2);
Config.setChromiumMultiProcessOnLinux(true);
Config.setChromiumDisableWebSecurity(true);
Config.setChromiumHeadlessMode(true);
