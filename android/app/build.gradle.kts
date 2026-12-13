plugins {
    id("com.android.application")
    kotlin("android")
}

android {
    namespace = "com.codyssey.docscan.app"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.codyssey.docscan.app"
        minSdk = 29          // MediaStore 상대 경로 저장 (저장소 권한 불필요)
        targetSdk = 35
        versionCode = 1
        versionName = "0.1 (phase 1)"
    }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    // 알고리즘 코어는 PC 에서 검증한 :core 의 소스를 그대로 쓴다. OpenCV 5 호환층(src/cv5)을 붙인다.
    sourceSets["main"].kotlin.srcDirs("../core/src/main/kotlin", "../core/src/cv5/kotlin")
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    // Python 기준 구현과 같은 OpenCV 5.1 (GrabCut 결과가 버전마다 조금 다르다: README 20.3)
    implementation("org.opencv:opencv:5.1.0")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    // (19차) 실시간 꼭짓점 검출: 미리보기 프레임을 받아 검출만 돌린다.
    implementation("androidx.camera:camera-core:1.3.4")
    implementation("androidx.camera:camera-camera2:1.3.4")
    implementation("androidx.camera:camera-lifecycle:1.3.4")
    implementation("androidx.camera:camera-view:1.3.4")
}
