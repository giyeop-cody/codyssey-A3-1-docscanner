import org.gradle.api.tasks.testing.TestDescriptor
import org.gradle.api.tasks.testing.TestListener
import org.gradle.api.tasks.testing.TestResult
import org.gradle.api.tasks.testing.TestResultType
import org.gradle.api.tasks.testing.logging.TestExceptionFormat

import org.jetbrains.kotlin.gradle.dsl.JvmTarget

println("::error::CONFIG-OK")

plugins { kotlin("jvm"); `java-library` }

// 다른 OpenCV Java API 로 컴파일만 확인할 때: -PopencvJar=<classes.jar> -Pcv=5 (예: Android AAR 5.1.0 의 classes.jar)
val opencvJar = providers.gradleProperty("opencvJar").orNull
// OpenCV 4/5 호환층 (src/cv4, src/cv5). PC 검증(openpnp)은 4.9 만 있어 기본 4.
val cv = providers.gradleProperty("cv").orNull ?: "4"
sourceSets { main { kotlin.srcDir("src/cv$cv/kotlin") } }

dependencies {
    // OpenCV Java API. 앱에서는 org.opencv:opencv (AAR) 가, PC 검증에서는 openpnp 가 같은 클래스를 제공한다.
    if (opencvJar != null) compileOnly(files(opencvJar)) else compileOnly("org.openpnp:opencv:4.9.0-0")
    testImplementation("org.openpnp:opencv:4.9.0-0")
    testImplementation(kotlin("test"))
}
java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }
tasks.test {
    useJUnitPlatform(); maxHeapSize = "2g"
    testLogging {
        events("failed")
        exceptionFormat = TestExceptionFormat.FULL
        showStandardStreams = true
    }
    // 실패한 테스트를 '::error' 워크플로 명령으로도 찍는다: GitHub 가 이를 체크 주석으로 남려 실행 로그를 받을 수
    // 없는 환경에서도 Checks API 로 실패 사유를 읽을 수 있다.
    addTestListener(object : TestListener {
        override fun beforeSuite(suite: TestDescriptor) {}
        override fun beforeTest(testDescriptor: TestDescriptor) {}
        override fun afterTest(desc: TestDescriptor, result: TestResult) {
            if (result.resultType == TestResultType.FAILURE) {
                val msg = (result.exception?.message ?: result.exception.toString()).replace("\n", " ").replace("\r", " ").take(600)
                println("::error title=${desc.className}.${desc.name}::$msg")
            }
        }
        override fun afterSuite(suite: TestDescriptor, result: TestResult) {
            if (suite.parent == null) println("::error::TESTS-DONE ${result.resultType} failed=${result.failedTestCount} passed=${result.successfulTestCount}")
        }
    })
}

// 네이티브 커널(src/main/cpp)을 PC 용으로 빌드해 시험에서 Kotlin 판과 비교한다. clang++ 가 없으면 건너뛴다 (Kotlin 판만 시험).
val hostNative by tasks.registering(Exec::class) {
    val src = file("src/main/cpp/docscan_native.cpp")
    val out = layout.buildDirectory.file("native/libdocscan_native.so").get().asFile
    val jh = File(System.getProperty("java.home"))
    inputs.file(src); outputs.file(out)
    onlyIf { listOf("/usr/bin/clang++", "/usr/local/bin/clang++").any { File(it).exists() } }
    doFirst { out.parentFile.mkdirs() }
    commandLine("clang++", "-std=c++17", "-O3", "-fPIC", "-shared", "-I${jh}/include", "-I${jh}/include/linux",
        src.absolutePath, "-o", out.absolutePath)
}
tasks.test {
    dependsOn(hostNative)
    systemProperty("java.library.path", layout.buildDirectory.dir("native").get().asFile.absolutePath)
}

// diagnostic run

