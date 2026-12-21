# Records docs/demo.gif with VHS (https://github.com/charmbracelet/vhs), from the repo root:  vhs docs/demo.tape
# Replays the real Token Factory result saved in tf_results/ (no API calls, costs nothing), then the doctor example.
Output docs/demo.gif
Set Shell "powershell"
Set FontSize 15
Set Width 1280
Set Height 640
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 40ms

Hide
Type `$env:PATH = "$PWD\.venv\Scripts;$env:PATH"; function prompt { "$ " }; Clear-Host`
Enter
Sleep 1s
Show

Type "jlbench load --replay tf_results"
Sleep 400ms
Enter
Sleep 6s

Type "jlbench doctor --file examples/oom.log --model Qwen/Qwen2.5-32B-Instruct"
Sleep 400ms
Enter
Sleep 5s
