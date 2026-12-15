$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Foundation, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
        $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation?1'
    } | Select-Object -First 1
    function Wait-WinRtResult($operation, [type]$resultType) {
        $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
        if (-not $task.Wait(5000)) { throw 'Windows OCR timed out.' }
        return $task.Result
    }
    $inputBytes = [Convert]::FromBase64String([Console]::In.ReadToEnd())
    if ($inputBytes.Length -gt 524288) { throw 'The OCR image exceeds the input limit.' }
    $memory = [System.IO.MemoryStream]::new($inputBytes, $false)
    try {
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($memory)
        try {
            $decoding = [Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)
            $decoder = Wait-WinRtResult $decoding ([Windows.Graphics.Imaging.BitmapDecoder])
            $max = [Math]::Min(3500, [Windows.Media.Ocr.OcrEngine]::MaxImageDimension)
            if ($decoder.PixelWidth -gt $max -or $decoder.PixelHeight -gt $max) {
                throw "Choose an image at most $max pixels on each side."
            }
            $format = [Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Foundation, ContentType=WindowsRuntime]::Bgra8
            $alpha = [Windows.Graphics.Imaging.BitmapAlphaMode, Windows.Foundation, ContentType=WindowsRuntime]::Premultiplied
            $decodingBitmap = $decoder.GetSoftwareBitmapAsync($format, $alpha)
            $bitmap = Wait-WinRtResult $decodingBitmap ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
                if ($null -eq $engine) { throw 'No Windows OCR language is installed for this profile.' }
                $result = Wait-WinRtResult ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $text = ($result.Lines | ForEach-Object { $_.Text }) -join [Environment]::NewLine
                if ([string]::IsNullOrWhiteSpace($text)) { throw 'Windows OCR found no readable text.' }
                [Console]::WriteLine((@{
                    text = $text.Substring(0, [Math]::Min(4600, $text.Length))
                    language = $engine.RecognizerLanguage.LanguageTag
                    width = $decoder.PixelWidth
                    height = $decoder.PixelHeight
                } | ConvertTo-Json -Compress))
            } finally { $bitmap.Dispose() }
        } finally { $stream.Dispose() }
    } finally { $memory.Dispose() }
} catch {
    [Console]::WriteLine((@{error = $_.Exception.Message} | ConvertTo-Json -Compress))
    exit 1
}
