import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins { kotlin("jvm"); application }

dependencies {
    implementation(project(":core"))
    implementation("org.openpnp:opencv:4.9.0-0")
}
java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }
application {
    mainClass.set("com.codyssey.docscan.verify.MainKt")
    applicationDefaultJvmArgs = listOf("-Xmx4g")
}
