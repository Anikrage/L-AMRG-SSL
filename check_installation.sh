#!/bin/bash
# Quick installation check script for L-AMRG-SSL

echo "🧠 L-AMRG-SSL Installation Checker"
echo "=================================="

# Make sure we're in the right directory
if [ ! -f "verify_installation.py" ]; then
    echo "❌ Error: verify_installation.py not found"
    echo "   Make sure you're in the L-AMRG-SSL root directory"
    exit 1
fi

# Run the verification script
echo "🔍 Running comprehensive installation verification..."
python3 verify_installation.py --auto-install --report

# Check exit code
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "✅ Installation verification PASSED!"
    echo "🚀 Ready to start L-AMRG-SSL development!"
    echo ""
    echo "Next steps:"
    echo "1. synapse login"
    echo "2. synapse get -r syn64952546"
    echo "3. python experiments/scripts/train_lamrgssl.py --dataset brats"
elif [ $EXIT_CODE -eq 1 ]; then
    echo ""
    echo "⚠️  Installation verification PARTIAL"
    echo "   Some non-critical components may be missing"
    echo "   Check the report for details"
elif [ $EXIT_CODE -eq 2 ]; then
    echo ""
    echo "❌ Installation verification FAILED"
    echo "   Critical components are missing"
    echo "   Please install missing dependencies"
else
    echo ""
    echo "❓ Installation verification encountered an error"
fi

exit $EXIT_CODE
