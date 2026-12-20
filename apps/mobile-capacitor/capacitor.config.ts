/**
 * Capacitor 6/7 configuration — Android APK first (Ubuntu 22.04 build), 100% iOS compatible.
 * Uses the exact compiled `./dist` bundle also served at `http://<lan-ip>:8080/mobile/`.
 */
const config = {
  appId: "ai.rebot.hub.mobile",
  appName: "ReBot Mobile",
  webDir: "dist",
  bundledWebRuntime: false,
  server: {
    cleartext: true,
    androidScheme: "http",
  },
  android: {
    allowMixedContent: true,
    backgroundColor: "#f4f7fb",
  },
  ios: {
    contentInset: "automatic",
    backgroundColor: "#f4f7fb",
    preferredContentMode: "mobile",
  },
};

export default config;
