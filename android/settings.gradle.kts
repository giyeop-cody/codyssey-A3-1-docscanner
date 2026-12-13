// 코어(순수 Kotlin + OpenCV Java API)는 PC JVM 에서도 빌드·검증된다.
// 앱 모듈은 Android SDK 가 있을 때만 포함한다 (local.properties 의 sdk.dir 또는 ANDROID_HOME).
pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
    // 버전만 정해 둔다. 모듈마다 필요한 플러그인만 받는다 (Android 플러그인은 :app 에서만).
    plugins {
        kotlin("jvm") version "2.0.21"
        kotlin("android") version "2.0.21"
        id("com.android.application") version "8.7.3"
    }
}
dependencyResolutionManagement {
    repositories { google(); mavenCentral() }
}
rootProject.name = "docscan-android"
include(":core", ":verify")

val sdk = System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT")
    ?: file("local.properties").takeIf { it.exists() }?.readLines()
        ?.firstOrNull { it.startsWith("sdk.dir=") }?.substringAfter("=")
if (sdk != null && file(sdk).exists()) include(":app")
