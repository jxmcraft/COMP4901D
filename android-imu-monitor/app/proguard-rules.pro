proguard-rules.pro for Android build
-keep class org.pytorch.** { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}

