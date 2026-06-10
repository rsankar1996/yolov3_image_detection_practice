import argparse
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    args = parser.parse_args()

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])

    print("ONNX Runtime providers:")
    print(session.get_providers())

    print("\nModel inputs:")
    for i, inp in enumerate(session.get_inputs()):
        print(f"Input {i}")
        print(f"  name : {inp.name}")
        print(f"  shape: {inp.shape}")
        print(f"  type : {inp.type}")

    print("\nModel outputs:")
    for i, out in enumerate(session.get_outputs()):
        print(f"Output {i}")
        print(f"  name : {out.name}")
        print(f"  shape: {out.shape}")
        print(f"  type : {out.type}")


if __name__ == "__main__":
    main()
