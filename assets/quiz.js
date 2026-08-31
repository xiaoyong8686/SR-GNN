document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-quiz]").forEach((quiz) => {
    const feedback = quiz.querySelector("[data-feedback]");
    quiz.querySelectorAll("button[data-correct]").forEach((button) => {
      button.addEventListener("click", () => {
        quiz.querySelectorAll("button[data-correct]").forEach((b) => {
          b.classList.remove("correct", "incorrect");
        });
        const ok = button.dataset.correct === "true";
        button.classList.add(ok ? "correct" : "incorrect");
        if (feedback) {
          feedback.textContent = ok ? "答对了。把这个判断记成形状地图的一部分。" : "还差一点。先回到上面的形状流，再重新判断。";
        }
      });
    });
  });
});
