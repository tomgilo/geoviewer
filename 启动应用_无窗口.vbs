' GeoViewer silent launcher - no console window (v4)
' Resolution order: local .venv -> system pythonw/python on PATH
' Double-click to start. Logs: geoviewer_qt_run.log (app writes it directly).
Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = scriptDir

Set env = WshShell.Environment("PROCESS")
env("PYTHONUTF8") = "1"
env("QT_QPA_PLATFORM_PLUGIN_PATH") = ""

venvPythonw = scriptDir & "\.venv\Scripts\pythonw.exe"
venvPython = scriptDir & "\.venv\Scripts\python.exe"
pluginDir = scriptDir & "\.venv\Lib\site-packages\PySide6\plugins"
appPy = scriptDir & "\app_qt.py"

If Not fso.FileExists(appPy) Then
    MsgBox "app_qt.py not found:" & vbCrLf & appPy, 16, "GeoViewer"
    WScript.Quit 1
End If

If fso.FileExists(venvPythonw) Then
    env("QT_QPA_PLATFORM_PLUGIN_PATH") = pluginDir
    cmd = """" & venvPythonw & """ -u """ & appPy & """"
ElseIf fso.FileExists(venvPython) Then
    env("QT_QPA_PLATFORM_PLUGIN_PATH") = pluginDir
    cmd = """" & venvPython & """ -u """ & appPy & """"
Else
    hasPythonw = (WshShell.Run("cmd /c where pythonw >nul", 0, True) = 0)
    If hasPythonw Then
        cmd = "pythonw -u """ & appPy & """"
    Else
        cmd = "python -u """ & appPy & """"
    End If
End If

WshShell.Run cmd, 0, False
