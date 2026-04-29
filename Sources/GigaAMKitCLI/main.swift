import Foundation
import GigaAMKit

private struct CLIOptions {
    var modelDirectory: String?
    var audioPaths: [String] = []
    var showInfo  = false
    var showHelp  = false
    var batchMode = false   // явный флаг; автоматически включается при >1 файлов
}

@main
struct GigaAMKitCLI {
    static func main() async throws {
        let options = try parse(arguments: Array(CommandLine.arguments.dropFirst()))

        if options.showHelp {
            printHelp()
            return
        }

        guard let modelDirectory = options.modelDirectory else {
            printHelp()
            throw GigaAMError.invalidArguments("Missing --model-dir")
        }

        // Модель грузится один раз независимо от числа файлов
        let recognizer = try GigaAMRecognizer(
            configuration: .init(
                modelDirectory: URL(fileURLWithPath: modelDirectory)
            )
        )

        if options.showInfo {
            print(recognizer.info())
            return
        }

        guard !options.audioPaths.isEmpty else {
            printHelp()
            throw GigaAMError.invalidArguments("Missing audio path")
        }

        let isBatch = options.batchMode || options.audioPaths.count > 1

        for path in options.audioPaths {
            let result = try await recognizer.transcribe(
                url: URL(fileURLWithPath: path)
            )

            if isBatch {
                // Формат: <path>\t<text>  — легко парсится построчно
                print("\(path)\t\(result.text)")
            } else {
                print(result.text)
            }
        }
    }

    private static func parse(arguments: [String]) throws -> CLIOptions {
        var options = CLIOptions()
        var index = 0

        while index < arguments.count {
            let arg = arguments[index]

            switch arg {
            case "--help", "-h":
                options.showHelp = true
                index += 1

            case "--info":
                options.showInfo = true
                index += 1

            case "--batch":
                options.batchMode = true
                index += 1

            case "--model-dir":
                let valueIndex = index + 1
                guard valueIndex < arguments.count else {
                    throw GigaAMError.invalidArguments("--model-dir requires a path")
                }
                options.modelDirectory = arguments[valueIndex]
                index += 2

            default:
                if arg.hasPrefix("--") {
                    throw GigaAMError.invalidArguments("Unknown option: \(arg)")
                }
                options.audioPaths.append(arg)
                index += 1
            }
        }

        return options
    }

    private static func printHelp() {
        print("""
        GigaAM v3 MLX CLI

        Usage:
          gigaamkit --model-dir <path> --info
          gigaamkit --model-dir <path> audio.wav
          gigaamkit --model-dir <path> file1.wav file2.wav file3.wav

        Options:
          --model-dir <path>   Path to model bundle directory
          --batch              Force batch output format (path\\ttext per line)
          --info               Print runtime and model info
          --help, -h           Show this help

        Batch output format (activated automatically with multiple files):
          /path/to/file1.wav\\tRecognized text one
          /path/to/file2.wav\\tRecognized text two

        Model bundle:
          https://huggingface.co/kruatech/gigaam-v3-mlx
        """)
    }
}