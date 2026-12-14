#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"

namespace {
using namespace llvm;

void findExpressions(Constant &Value, SmallVectorImpl<Constant *> &Expressions) {
    if (isa<ConstantExpr>(Value)) {
        Expressions.push_back(&Value);
        return;
    }
    if (auto *Vector = dyn_cast<ConstantVector>(&Value)) {
        for (Use &Element : Vector->operands())
            findExpressions(*cast<Constant>(Element.get()), Expressions);
    }
}

struct PrepareNsan : PassInfoMixin<PrepareNsan> {
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
        bool Changed = false;
        for (Function &F : M) {
            if (F.isDeclaration() ||
                !F.hasFnAttribute(Attribute::SanitizeNumericalStability))
                continue;

            SmallVector<Constant *> Expressions;
            for (BasicBlock &Block : F)
                for (Instruction &Instruction : Block)
                    for (Use &Operand : Instruction.operands())
                        if (Operand->getType()->isFPOrFPVectorTy())
                            if (auto *Value = dyn_cast<Constant>(Operand.get()))
                                findExpressions(*Value, Expressions);

            // Rust can place a relocated address in floating-point storage.
            // NSan cannot widen that ConstantExpr at compile time. LLVM's
            // materializer gives it the existing runtime bitcast path and
            // places incoming PHI values in their predecessor blocks.
            Changed |= convertUsersOfConstantsToInstructions(
                Expressions, &F, /*RemoveDeadConstants=*/false,
                /*IncludeSelf=*/true);
        }
        return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};
}

extern "C" LLVM_ATTRIBUTE_WEAK llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {LLVM_PLUGIN_API_VERSION, "antecedent-nsan-prepare", LLVM_VERSION_STRING,
            [](llvm::PassBuilder &Builder) {
                Builder.registerPipelineParsingCallback(
                    [](llvm::StringRef Name, llvm::ModulePassManager &Passes,
                       llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
                        if (Name != "antecedent-nsan-prepare")
                            return false;
                        Passes.addPass(PrepareNsan());
                        return true;
                    });
            }};
}
