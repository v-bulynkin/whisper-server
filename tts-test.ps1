Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile("$PSScriptRoot\test-en.wav")
$s.Speak("Hello, this is a test of speech recognition with a small model.")
$s.Dispose()
Write-Host "TTS_DONE"
