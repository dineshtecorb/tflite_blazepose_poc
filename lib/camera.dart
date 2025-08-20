import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'dart:math' as math;
import 'dart:async';

typedef Callback = void Function(List<dynamic> list, int h, int w);

class Camera extends StatefulWidget {
  final List<CameraDescription> cameras;
  final Callback setRecognitions;
  final String model;

  const Camera(this.cameras, this.model, this.setRecognitions, {super.key});

  @override
  CameraState createState() => CameraState();
}

class CameraState extends State<Camera> {
  late CameraController controller;
  bool isDetecting = false;
  Interpreter? _interpreter;
  int inputSize = 256; // BlazePose Lightning expects 256x256 input

  @override
  void initState() {
    super.initState();
    _loadModel();
    _initCamera();
  }

  Future<void> _loadModel() async {
    try {
      _interpreter =
          await Interpreter.fromAsset('assets/blazepose_lightning.tflite');
      _interpreter?.getInputTensor(0).shape.toList();
    } catch (e) {
      print('Error loading model: $e');
    }
  }

  void _initCamera() {
    if (widget.cameras.isEmpty) {
      print('No camera is found');
      return;
    }
    controller = CameraController(
      widget.cameras[0],
      ResolutionPreset.high,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    controller.initialize().then((_) {
      if (!mounted) return;
      setState(() {});
      controller.startImageStream((CameraImage img) async {
        if (!isDetecting && _interpreter != null) {
          isDetecting = true;
          int startTime = DateTime.now().millisecondsSinceEpoch;

          // Preprocess image
          var input = await _preprocess(img);
          // Prepare output buffer
          var outputShapes =
              _interpreter!.getOutputTensors().map((t) => t.shape).toList();
          var outputTypes =
              _interpreter!.getOutputTensors().map((t) => t.type).toList();
          Map<int, Object> outputs = {};
          for (int i = 0; i < outputShapes.length; i++) {
            outputs[i] =
                List.filled(outputShapes[i].reduce((a, b) => a * b), 0.0)
                    .reshape(outputShapes[i]);
          }

          // Run inference
          _interpreter!.runForMultipleInputs([input as Object], outputs);

          // Postprocess output (dummy, replace with actual logic)
          List<dynamic> recognitions = outputs.values.toList();

          int endTime = DateTime.now().millisecondsSinceEpoch;
          print("Detection took  [32m${endTime - startTime} ms [0m");

          widget.setRecognitions(recognitions, img.height, img.width);
          isDetecting = false;
        }
      });
    });
  }

  // Preprocess CameraImage to Float32 input tensor (normalize, resize)
  Future<List<List<List<List<double>>>>?> _preprocess(CameraImage image) async {
    try {
      print("Preprocess started");
      int width = image.width;
      int height = image.height;
      List<int> rgb = _yuv420ToRgb(image);
      // Resize to inputSize x inputSize
      List<List<List<double>>> resized = List.generate(
        inputSize,
        (y) => List.generate(
          inputSize,
          (x) => List.filled(3, 0.0),
        ),
      );
      for (int y = 0; y < inputSize; y++) {
        for (int x = 0; x < inputSize; x++) {
          int srcX = (x * width / inputSize).floor();
          int srcY = (y * height / inputSize).floor();
          int idx = (srcY * width + srcX) * 3;
          resized[y][x][0] = rgb[idx] / 255.0;
          resized[y][x][1] = rgb[idx + 1] / 255.0;
          resized[y][x][2] = rgb[idx + 2] / 255.0;
        }
      }
      print("Preprocess finished");
      return [resized];
    } catch (e, stack) {
      print("Error in _preprocess: $e\n$stack");
      return []; // or rethrow, or handle as appropriate
    }
  }

  // Convert YUV420 to RGB (naive, not optimized)
  List<int> _yuv420ToRgb(CameraImage image) {
    final int width = image.width;
    final int height = image.height;
    final int uvRowStride = image.planes[1].bytesPerRow;
    final int uvPixelStride = image.planes[1].bytesPerPixel ?? 1;
    List<int> rgb = List.filled(width * height * 3, 0);
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final int uvIndex = uvPixelStride * (x ~/ 2) + uvRowStride * (y ~/ 2);
        final int index = y * width + x;
        final int yp = image.planes[0].bytes[index];
        final int up = image.planes[1].bytes[uvIndex];
        final int vp =
            image.planes.length > 2 ? image.planes[2].bytes[uvIndex] : 128;
        int r = (yp + (1.370705 * (vp - 128))).round();
        int g =
            (yp - (0.337633 * (up - 128)) - (0.698001 * (vp - 128))).round();
        int b = (yp + (1.732446 * (up - 128))).round();
        rgb[index * 3] = r.clamp(0, 255);
        rgb[index * 3 + 1] = g.clamp(0, 255);
        rgb[index * 3 + 2] = b.clamp(0, 255);
      }
    }
    return rgb;
  }

  @override
  void dispose() {
    controller.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!controller.value.isInitialized) {
      return Container();
    }
    var tmp = MediaQuery.of(context).size;
    var screenH = math.max(tmp.height, tmp.width);
    var screenW = math.min(tmp.height, tmp.width);
    tmp = controller.value.previewSize!;
    var previewH = math.max(tmp.height, tmp.width);
    var previewW = math.min(tmp.height, tmp.width);
    var screenRatio = screenH / screenW;
    var previewRatio = previewH / previewW;
    return OverflowBox(
      maxHeight:
          screenRatio > previewRatio ? screenH : screenW / previewW * previewH,
      maxWidth:
          screenRatio > previewRatio ? screenH / previewH * previewW : screenW,
      child: CameraPreview(controller),
    );
  }
}
