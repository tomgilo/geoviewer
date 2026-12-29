' GeoViewer silent launcher - no console window
' Double-click to start. Logs: geoviewer_qt_run.log (app writes it directly).
Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = scriptDir

Set env = WshShell.Environment("PROCESS")
env("QT_QPA_PLATFORM_PLUGIN_PATH") = scriptDir & "\.venv\Lib\site-packages\PySide6\plugins"
env("PYTHONUTF8") = "1"

pythonw = scriptDir & "\.venv\Scripts\pythonw.exe"
appPy = scriptDir & "\app_qt.py"

If Not fso.FileExists(pythonw) Then
    MsgBox "pythonw.exe not found:" & vbCrLf & pythonw, 16, "GeoViewer"
    WScript.Quit 1
End If
If Not fso.FileExists(appPy) Then
    MsgBox "app_qt.py not found:" & vbCrLf & appPy, 16, "GeoViewer"
    WScript.Quit 1
End If

cmd = """" & pythonw & """ -u """ & appPy & """"
WshShell.Run cmd, 0, False
