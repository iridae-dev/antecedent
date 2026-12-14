; Optimized Rust can store relocated pointer bits in the same slot as an f64.
target triple = "x86_64-unknown-linux-gnu"

@error_payload = external global i8

define void @store_result(ptr %storage, i1 %success, double %value) sanitize_numerical_stability {
entry:
  br i1 %success, label %ok, label %error
ok:
  br label %done
error:
  br label %done
done:
  %payload = phi double [ %value, %ok ], [ bitcast (i64 ptrtoint (ptr @error_payload to i64) to double), %error ]
  store double %payload, ptr %storage
  ret void
}
